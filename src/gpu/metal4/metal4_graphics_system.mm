// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/metal4_graphics_system.h"

#include "metal4_gs_internal.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/threading.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/ucode/module_info.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"
#include "xello/memory/module_info.h"

#include <mach/mach_time.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_vblank_interval_us = 100U;

constexpr std::string_view k_readback_mode_cvar_name = "gpu.readback_mode";
constexpr std::string_view k_half_pixel_offset_cvar_name = "gpu.half_pixel_offset";
constexpr std::string_view k_resolution_scale_cvar_name = "gpu.resolution_scale";
constexpr std::uint32_t k_min_resolution_scale = 1U;
constexpr std::uint32_t k_max_resolution_scale = 3U;

// Avivo display controller D1MODE_INT_STATUS / D1MODE_VBLANK_STATUS (MMIO 0x7FC86544 -> reg
// 0x1951): retail d3d9.lib's VBlank ISR tests bit 0 (0x1) before running its VBlank handler
// (clearing SCRATCH_REG1 for VSync-throttled titles) and acknowledges via MMIO write.
constexpr std::uint32_t k_reg_d1mode_int_status = 0x1951U;
constexpr std::uint32_t k_d1mode_vblank_status_bit = 0x1U;

[[nodiscard]] MTLCompareFunction MapCompareFunction(CompareFunction fn) noexcept {
  switch (fn) {
    case CompareFunction::kNever:
      return MTLCompareFunctionNever;
    case CompareFunction::kLess:
      return MTLCompareFunctionLess;
    case CompareFunction::kEqual:
      return MTLCompareFunctionEqual;
    case CompareFunction::kLessEqual:
      return MTLCompareFunctionLessEqual;
    case CompareFunction::kGreater:
      return MTLCompareFunctionGreater;
    case CompareFunction::kNotEqual:
      return MTLCompareFunctionNotEqual;
    case CompareFunction::kGreaterEqual:
      return MTLCompareFunctionGreaterEqual;
    case CompareFunction::kAlways:
      return MTLCompareFunctionAlways;
  }
  return MTLCompareFunctionAlways;
}

[[nodiscard]] MTLStencilOperation MapStencilOp(StencilOp op) noexcept {
  switch (op) {
    case StencilOp::kKeep:
      return MTLStencilOperationKeep;
    case StencilOp::kZero:
      return MTLStencilOperationZero;
    case StencilOp::kReplace:
      return MTLStencilOperationReplace;
    case StencilOp::kIncrClamp:
      return MTLStencilOperationIncrementClamp;
    case StencilOp::kDecrClamp:
      return MTLStencilOperationDecrementClamp;
    case StencilOp::kInvert:
      return MTLStencilOperationInvert;
    case StencilOp::kIncrWrap:
      return MTLStencilOperationIncrementWrap;
    case StencilOp::kDecrWrap:
      return MTLStencilOperationDecrementWrap;
  }
  return MTLStencilOperationKeep;
}

[[nodiscard]] std::uint32_t BuildTextureSlotMask(const ucode::ShaderMetadata& md) noexcept {
  std::uint32_t mask = 0U;
  for (const auto& tb : md.texture_bindings) {
    if (tb.fetch_slot < ucode::max_texture_bindings) {
      mask |= (1U << tb.fetch_slot);
    }
  }
  return mask;
}

[[nodiscard]] VFetch0Layout ExtractPrimaryFloatPositionVFetch(
    const ucode::ShaderMetadata& md) noexcept {
  VFetch0Layout fallback{};
  for (const auto& vb : md.vertex_bindings) {
    if (vb.fetch_slot >= ucode::max_vertex_fetch_slots || vb.stride < 2U || vb.stride > 32U ||
        vb.offset < 0) {
      continue;
    }
    const bool is_float_xy = (vb.format == ucode::VertexFormat::k32_32Float ||
                              vb.format == ucode::VertexFormat::k32_32_32Float ||
                              vb.format == ucode::VertexFormat::k32_32_32_32Float);
    if (!is_float_xy) {
      continue;
    }
    const VFetch0Layout cand{
        .fetch_slot = static_cast<std::uint8_t>(vb.fetch_slot),
        .stride_dwords = static_cast<std::uint32_t>(vb.stride),
        .offset_dwords = static_cast<std::uint32_t>(vb.offset),
        .valid = true,
    };
    if (vb.fetch_slot == 0U) {
      return cand;
    }
    if (!fallback.valid) {
      fallback = cand;
    }
  }
  return fallback;
}

std::mutex g_readback_cvar_mutex;
std::atomic<bool> g_readback_cvar_registered{false};
std::atomic<std::uint8_t> g_cached_readback_mode{static_cast<std::uint8_t>(ReadbackMode::kAuto)};
std::mutex g_half_pixel_cvar_mutex;
std::atomic<bool> g_half_pixel_cvar_registered{false};
std::atomic<bool> g_cached_half_pixel_offset{true};
std::mutex g_res_scale_cvar_mutex;
std::atomic<bool> g_res_scale_cvar_registered{false};
std::atomic<std::uint32_t> g_cached_resolution_scale{1U};

void EnsureEdramModeCacheRegistered() { RegisterEdramModeCVar(); }

}  // namespace

// D3D9-GAP-04: Canonical 64-bit Tier-A MTLDepthStencilState cache key. Fields that do not affect
// the resulting Metal state (Z func/write when Z is disabled, stencil fields when stencil is
// disabled, back-face fields when two-sided stencil is disabled) are normalized to zero so
// semantically identical register states share one MTLDepthStencilState.
std::uint64_t BuildDepthStencilKey(const RbDepthControl& dc, const RbStencilRefMask& front_rm,
                                   const RbStencilRefMask& back_rm) noexcept {
  std::uint64_t key = 0U;
  if (dc.z_enable()) {
    key |= 1ULL | (dc.z_write_enable() ? 2ULL : 0ULL) |
           (static_cast<std::uint64_t>(dc.z_func()) << 2U);
  }
  if (dc.stencil_enable()) {
    key |= 1ULL << 5U;
    // RB_DEPTHCONTROL[19:8] = front stencil func/fail/zpass/zfail.
    key |= static_cast<std::uint64_t>(dc.raw & 0x000FFF00U);
    key |= static_cast<std::uint64_t>(front_rm.stencil_mask()) << 32U;
    key |= static_cast<std::uint64_t>(front_rm.stencil_write_mask()) << 40U;
    if (dc.backface_enable()) {
      key |= 1ULL << 6U;
      // RB_DEPTHCONTROL[31:20] = back stencil func/fail/zpass/zfail.
      key |= static_cast<std::uint64_t>(dc.raw & 0xFFF00000U);
      key |= static_cast<std::uint64_t>(back_rm.stencil_mask()) << 48U;
      key |= static_cast<std::uint64_t>(back_rm.stencil_write_mask()) << 56U;
    }
  }
  return key;
}

void RegisterReadbackModeCVar() {
  std::scoped_lock lock(g_readback_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_readback_mode_cvar_name).has_value();
  auto cvar = reg.Register<std::string>(
      "gpu", "readback_mode", std::string("auto"),
      "Zero-copy UMA GPU-to-CPU readback mode: auto | none | fast | full");
  g_cached_readback_mode.store(static_cast<std::uint8_t>(ParseReadbackMode(cvar.Get())),
                               std::memory_order_relaxed);
  if (!already_present || !g_readback_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* s = std::get_if<std::string>(&snap.value)) {
        g_cached_readback_mode.store(static_cast<std::uint8_t>(ParseReadbackMode(*s)),
                                     std::memory_order_relaxed);
      }
    });
    g_readback_cvar_registered.store(true, std::memory_order_release);
  }
}

void RegisterHalfPixelOffsetCVar() {
  std::scoped_lock lock(g_half_pixel_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_half_pixel_offset_cvar_name).has_value();
  auto cvar = reg.Register<bool>(
      "gpu", "half_pixel_offset", true,
      "Apply D3D9 (0,0) -> Metal (0.5,0.5) half-pixel alignment when PA_SU_VTX_CNTL::pix_center=0");
  g_cached_half_pixel_offset.store(cvar.Get(), std::memory_order_relaxed);
  if (!already_present || !g_half_pixel_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* b = std::get_if<bool>(&snap.value)) {
        g_cached_half_pixel_offset.store(*b, std::memory_order_relaxed);
      }
    });
    g_half_pixel_cvar_registered.store(true, std::memory_order_release);
  }
}

bool GetConfiguredHalfPixelOffset() noexcept {
  if (g_half_pixel_cvar_registered.load(std::memory_order_acquire)) {
    return g_cached_half_pixel_offset.load(std::memory_order_relaxed);
  }
  try {
    const auto val = xello::base::CVarRegistry::Instance().Get<bool>(k_half_pixel_offset_cvar_name);
    return val.value_or(true);
  } catch (...) {
    return true;
  }
}

void RegisterResolutionScaleCVar() {
  std::scoped_lock lock(g_res_scale_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_resolution_scale_cvar_name).has_value();
  auto cvar = reg.Register<std::int64_t>(
      "gpu", "resolution_scale", 1,
      "Internal render resolution scale multiplier (1 = 720p, 2 = 1440p, 3 = 2160p)");
  const auto clamped = static_cast<std::uint32_t>(
      std::clamp<std::int64_t>(cvar.Get(), k_min_resolution_scale, k_max_resolution_scale));
  g_cached_resolution_scale.store(clamped, std::memory_order_relaxed);
  if (!already_present || !g_res_scale_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* v = std::get_if<std::int64_t>(&snap.value)) {
        g_cached_resolution_scale.store(static_cast<std::uint32_t>(std::clamp<std::int64_t>(
                                            *v, k_min_resolution_scale, k_max_resolution_scale)),
                                        std::memory_order_relaxed);
      }
    });
    g_res_scale_cvar_registered.store(true, std::memory_order_release);
  }
}

std::uint32_t GetConfiguredResolutionScale() noexcept {
  try {
    const auto val =
        xello::base::CVarRegistry::Instance().Get<std::int64_t>(k_resolution_scale_cvar_name);
    if (val.has_value()) {
      return static_cast<std::uint32_t>(
          std::clamp<std::int64_t>(*val, k_min_resolution_scale, k_max_resolution_scale));
    }
  } catch (...) {
    return g_res_scale_cvar_registered.load(std::memory_order_acquire)
               ? g_cached_resolution_scale.load(std::memory_order_relaxed)
               : 1U;
  }
  if (g_res_scale_cvar_registered.load(std::memory_order_acquire)) {
    return g_cached_resolution_scale.load(std::memory_order_relaxed);
  }
  return 1U;
}

ReadbackMode ParseReadbackMode(std::string_view value) noexcept {
  // Stack-allocated ASCII normalization to keep ParseReadbackMode strictly noexcept.
  std::array<char, 16U> buf{};
  std::size_t len = 0U;
  for (const char ch : value) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      continue;
    }
    if (len >= buf.size()) {
      return ReadbackMode::kAuto;
    }
    buf[len++] = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const std::string_view lower(buf.data(), len);
  if (lower == "none" || lower == "off" || lower == "disabled") {
    return ReadbackMode::kNone;
  }
  if (lower == "fast" || lower == "async") {
    return ReadbackMode::kFast;
  }
  if (lower == "full" || lower == "exact" || lower == "sync") {
    return ReadbackMode::kFull;
  }
  return ReadbackMode::kAuto;
}

std::string_view ReadbackModeName(ReadbackMode mode) noexcept {
  switch (mode) {
    case ReadbackMode::kAuto:
      return "auto";
    case ReadbackMode::kNone:
      return "none";
    case ReadbackMode::kFast:
      return "fast";
    case ReadbackMode::kFull:
      return "full";
  }
  return "auto";
}

ReadbackMode GetConfiguredReadbackMode() noexcept {
  if (g_readback_cvar_registered.load(std::memory_order_acquire)) {
    return static_cast<ReadbackMode>(g_cached_readback_mode.load(std::memory_order_relaxed));
  }
  try {
    const auto val =
        xello::base::CVarRegistry::Instance().Get<std::string>(k_readback_mode_cvar_name);
    if (!val.has_value()) {
      return ReadbackMode::kAuto;
    }
    return ParseReadbackMode(*val);
  } catch (...) {
    return ReadbackMode::kAuto;
  }
}

ReadbackMode ResolveEffectiveReadbackMode(ReadbackMode configured,
                                          std::uint32_t /*title_id*/) noexcept {
  return (configured == ReadbackMode::kAuto) ? ReadbackMode::kFast : configured;
}

ReadbackMode Metal4GraphicsSystem::Impl::ConfiguredReadbackMode() const noexcept {
  std::scoped_lock lock(state_mutex);
  return has_explicit_readback_mode ? explicit_readback_mode : GetConfiguredReadbackMode();
}

ReadbackMode Metal4GraphicsSystem::Impl::EffectiveReadbackMode() const noexcept {
  const std::uint32_t tid = active_title_id.load(std::memory_order_acquire);
  return ResolveEffectiveReadbackMode(ConfiguredReadbackMode(),
                                      (tid != 0U) ? tid : config.title_id);
}

void Metal4GraphicsSystem::Impl::SyncTierPolicyStatsLocked() noexcept {
  const EdramTierPolicyStats pstats = edram_rov_engine.tier_policy().Stats();
  tier_a_passes.store(pstats.tier_a_passes, std::memory_order_relaxed);
  tier_b_passes.store(pstats.tier_b_passes, std::memory_order_relaxed);
  tier_escalations.store(pstats.escalations_to_tier_b, std::memory_order_relaxed);
  tier_deescalations.store(pstats.deescalations_to_tier_a, std::memory_order_relaxed);
}

bool Metal4GraphicsSystem::Impl::AllocateRenderTargetsLocked(std::uint32_t width,
                                                             std::uint32_t height) {
  id<MTLDevice> device = context.impl()->device;
  if (device == nil) {
    return false;
  }

  const std::uint32_t w = std::clamp(width, k_min_rt_dim, k_max_rt_dim);
  const std::uint32_t h = std::clamp(height, k_min_rt_dim, k_max_rt_dim);

  @autoreleasepool {
    color_texture = nil;
    for (auto& rb : readback_buffers) {
      if (rb != nil) {
        context.impl()->RemoveResidentAllocation(rb);
        rb = nil;
      }
    }

    // Triple-buffered readback staging buffers (StorageModeShared | Untracked).
    readback_bytes_per_row =
        xello::base::AlignUp(static_cast<std::size_t>(w) * 4U, k_readback_row_alignment);
    readback_slot_bytes_per_row.fill(readback_bytes_per_row);
    readback_alloc_width = w;
    readback_alloc_height = h;
    if (config.enable_readback_capture) {
      const std::size_t total_rb_bytes = readback_bytes_per_row * static_cast<std::size_t>(h);
      const MTLResourceOptions rb_opts =
          MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
      for (std::uint32_t i = 0U; i < Metal4Context::max_frames_in_flight; ++i) {
        readback_buffers[i] = [device newBufferWithLength:total_rb_bytes options:rb_opts];
        if (readback_buffers[i] == nil) {
          return false;
        }
        readback_buffers[i].label = [NSString stringWithFormat:@"Xello-Readback-%u", i];
        context.impl()->AddResidentAllocation(readback_buffers[i]);
      }
    }

    rt_width = w;
    rt_height = h;
    edram_rt_width = w;
    edram_rt_height = h;
    has_completed_readback = false;
    last_readback_fence = 0U;

    // Pre-warm default EdramManager pass surfaces (Private Lossless color + depth).
    EdramRenderPassRequest warmup{};
    warmup.width = w;
    warmup.height = h;
    warmup.msaa_samples = MsaaSamples::k1X;
    warmup.transient_color = !config.enable_readback_capture;
    warmup.transient_depth = !config.enable_readback_capture;
    warmup.force_tier_a = true;
    warmup.pass_desc.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = 0U,
        .pitch_pixels = w,
        .height_pixels = h,
        .msaa_samples = MsaaSamples::k1X,
        .color_format = ColorRenderTargetFormat::k_8_8_8_8,
    };
    warmup.pass_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = 1024U,
        .pitch_pixels = w,
        .height_pixels = h,
        .msaa_samples = MsaaSamples::k1X,
        .depth_format = DepthRenderTargetFormat::kD24S8,
    };
    if (edram_manager.IsInitialized()) {
      if (!edram_manager.PrepareRenderPass(warmup, &active_edram_pass)) {
        return false;
      }
      edram_manager.ResetTileTracker();
      edram_manager.ResetStats();
      if (edram_manager.rov_engine() != &edram_rov_engine) {
        edram_rov_engine.tier_policy().Reset();
      }
      active_pass_is_rov = false;
      active_pass_msaa = MsaaSamples::k1X;
      active_pass_pitch_px = w;
      active_pass_edram_height = h;
      frame_cleared_color = false;
      frame_cleared_depth = false;
      pending_color_clears.clear();
      pending_depth_clears.clear();
      color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
    }
    return true;
  }
}

id<MTLDepthStencilState> Metal4GraphicsSystem::Impl::GetOrCreateDepthStencilStateLocked(
    const RbDepthControl& dc, const RbStencilRefMask& front_rm, const RbStencilRefMask& back_rm) {
  const std::uint64_t key = BuildDepthStencilKey(dc, front_rm, back_rm);
  if (key == last_dss_key && last_bound_dss != nil) {
    return last_bound_dss;
  }
  if (const auto it = depth_stencil_cache.find(key); it != depth_stencil_cache.end()) {
    return it->second;
  }
  @autoreleasepool {
    MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
    desc.depthCompareFunction =
        dc.z_enable() ? MapCompareFunction(dc.z_func()) : MTLCompareFunctionAlways;
    desc.depthWriteEnabled = (dc.z_enable() && dc.z_write_enable()) ? YES : NO;
    // D3D9-GAP-04: Full Tier-A single-sided + two-sided (backface_enable) stencil from
    // RB_DEPTHCONTROL, RB_STENCILREFMASK and RB_STENCILREFMASK_BF. Metal's front face follows
    // setFrontFacingWinding (PA_SU_SC_MODE_CNTL::face), matching Xenos face classification.
    if (dc.stencil_enable()) {
      MTLStencilDescriptor* front = [[MTLStencilDescriptor alloc] init];
      front.stencilCompareFunction = MapCompareFunction(dc.stencil_func());
      front.stencilFailureOperation = MapStencilOp(dc.stencil_fail());
      front.depthFailureOperation = MapStencilOp(dc.stencil_zfail());
      front.depthStencilPassOperation = MapStencilOp(dc.stencil_zpass());
      front.readMask = front_rm.stencil_mask();
      front.writeMask = front_rm.stencil_write_mask();
      desc.frontFaceStencil = front;

      if (dc.backface_enable()) {
        MTLStencilDescriptor* back = [[MTLStencilDescriptor alloc] init];
        back.stencilCompareFunction = MapCompareFunction(dc.stencil_func_bf());
        back.stencilFailureOperation = MapStencilOp(dc.stencil_fail_bf());
        back.depthFailureOperation = MapStencilOp(dc.stencil_zfail_bf());
        back.depthStencilPassOperation = MapStencilOp(dc.stencil_zpass_bf());
        back.readMask = back_rm.stencil_mask();
        back.writeMask = back_rm.stencil_write_mask();
        desc.backFaceStencil = back;
      } else {
        desc.backFaceStencil = front;
      }
    }
    id<MTLDepthStencilState> dss = [context.impl()->device newDepthStencilStateWithDescriptor:desc];
    depth_stencil_cache.emplace(key, dss);
    return dss;
  }
}

void Metal4GraphicsSystem::Impl::EndRenderEncoderLocked() {
  if (active_render_encoder == nil) {
    return;
  }
  if (active_vs_uses_memexport || active_ps_uses_memexport) {
    const BarrierRecord prod = barrier_tracker.PlanProducerBarrier(
        ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
        GpuStage::kVertex | GpuStage::kDispatch | GpuStage::kBlit,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(active_render_encoder, prod);
    if (!prod.IsNoOp()) {
      memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
    }
  }
  [active_render_encoder endEncoding];
  active_render_encoder = nil;
  active_pass_is_rov = false;
  active_pass_is_attachmentless_memexport = false;
  argument_tables_dirty = false;
  encoder_vis_mode_active = false;
  barrier_tracker.EndEncoder();
}

void Metal4GraphicsSystem::Impl::SyncVisibilityResultModeLocked(const RegisterFile& regs) noexcept {
  if (active_render_encoder == nil || visibility_result_buffer == nil) {
    return;
  }
  // S6-GPU-04: On Tier-B ROV passes, exact per-sample occlusion counting (respecting ROV Z/S
  // tests, 2x/4x MSAA sample counts, and zfail_op != KEEP stencil writes) is performed via atomic
  // adds to [[buffer(6)]] inside xenos_rov_edram_om_commit; disable hardware counting to prevent
  // double-counting or false counts on failed-Z stencil writes.
  if (active_pass_is_rov) {
    if (encoder_vis_mode_active) {
      [active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
      encoder_vis_mode_active = false;
    }
    return;
  }
  const bool want_viz = viz_query_active;
  const bool want_zpd =
      !want_viz && (zpd_counting_active || (regs.Read(Register::kRbSampleCountCtl) != 0U));
  const bool want_active = want_viz || want_zpd;
  const std::uint32_t want_slot = want_viz ? active_viz_query_slot : k_zpd_visibility_slot;
  if (want_active) {
    if (!encoder_vis_mode_active || encoder_vis_slot != want_slot) {
      [active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeCounting
                                              offset:static_cast<NSUInteger>(want_slot) * 8U];
      encoder_vis_mode_active = true;
      encoder_vis_slot = want_slot;
    }
  } else if (encoder_vis_mode_active) {
    [active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    encoder_vis_mode_active = false;
  }
}

void Metal4GraphicsSystem::Impl::RecordDrawForZpdLocked(const RegisterFile& regs) noexcept {
  if (!viz_query_active &&
      (zpd_counting_active || (regs.Read(Register::kRbSampleCountCtl) != 0U))) {
    ++draws_since_last_zpd;
  }
}

void Metal4GraphicsSystem::Impl::HarvestCompletedZpdSlotLocked() noexcept {
  if (visibility_result_cpu_ptr != nullptr) {
    const std::uint64_t delta = visibility_result_cpu_ptr[k_zpd_visibility_slot];
    visibility_result_cpu_ptr[k_zpd_visibility_slot] = 0ULL;
    zpd_running_sample_count += delta;
  }
  draws_since_last_zpd = 0U;
}

void Metal4GraphicsSystem::Impl::NotifyGpuMemoryWriteLocked(std::uint32_t phys_addr,
                                                            std::uint32_t byte_len) noexcept {
  if (byte_len == 0U) {
    return;
  }
  if (memory != nullptr && memory->IsInitialized()) {
    memory->dirty_tracker().MarkRangeDirty(phys_addr, byte_len);
  }
  if (texture_cache.IsInitialized()) {
    texture_cache.MarkGpuWrittenRange(phys_addr, byte_len);
  }
}

void Metal4GraphicsSystem::Impl::MarkMemExportDirtyPagesLocked() noexcept {
  for (std::uint32_t s = 0U; s < ucode::max_memexport_streams; ++s) {
    const ucode::MemExportDirtyRange range = ucode::ComputeMemExportDirtyRange(
        cached_fetch_layout.memexport_streams[s], static_cast<std::uint8_t>(s));
    if (range.size_bytes > 0U) {
      NotifyGpuMemoryWriteLocked(range.physical_base_bytes, range.size_bytes);
    }
  }
}

bool Metal4GraphicsSystem::Impl::EnsureFrameActiveLocked() {
  if (context.IsFrameActive()) {
    return true;
  }
  if (!context.BeginFrame()) {
    return false;
  }
  rgb_vfetch_overflow_offset = 0U;
  barrier_tracker.BeginCommandBuffer();
  state_force_rebind = true;
  cached_sys_gpu_addr = 0U;
  cached_vs_const_gpu_addr = 0U;
  cached_ps_const_gpu_addr = 0U;
  cached_fetch_gpu_addr = 0U;
  return true;
}

bool Metal4GraphicsSystem::Impl::EncodeDeferredMemoryWritesLocked(id<MTL4CommandBuffer> cmd_buf) {
  if (pending_deferred_mem_writes.empty()) {
    return true;
  }
  if (cmd_buf == nil || !context.HasGuestRamBuffer()) {
    return false;
  }
  id<MTLBuffer> const_ring_buf = context.impl()->constant_ring_buffer;
  id<MTLBuffer> guest_ram_buf = context.impl()->guest_ram_buffer;
  if (const_ring_buf == nil || guest_ram_buf == nil) {
    return false;
  }

  const std::size_t total_bytes = pending_deferred_mem_words.size() * sizeof(std::uint32_t);
  if (total_bytes == 0U) {
    pending_deferred_mem_writes.clear();
    return true;
  }

  const ConstantRingSlice slice = context.AllocateConstants(total_bytes, 16U);
  if (!slice.valid()) {
    return false;
  }
  std::memcpy(slice.cpu_ptr, pending_deferred_mem_words.data(), total_bytes);

  EndRenderEncoderLocked();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  comp_enc.label = @"Xello-DeferredMemWrite-Blit";
  barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
  [comp_enc barrierAfterQueueStages:MTLStageAll
                       beforeStages:MTLStageBlit
                  visibilityOptions:MTL4VisibilityOptionDevice];

  for (std::size_t i = 0U; i < pending_deferred_mem_writes.size(); ++i) {
    const DeferredMemWriteEntry& entry = pending_deferred_mem_writes[i];
    const std::uint64_t copy_bytes =
        static_cast<std::uint64_t>(entry.word_count) * sizeof(std::uint32_t);
    if (copy_bytes == 0U ||
        static_cast<std::uint64_t>(entry.phys_addr) + copy_bytes > context.GuestRamSizeBytes()) {
      continue;
    }
    const std::uint64_t dst_begin = entry.phys_addr;
    const std::uint64_t dst_end = dst_begin + copy_bytes;
    bool overlaps_prior = false;
    for (std::size_t j = 0U; j < i; ++j) {
      const DeferredMemWriteEntry& prev = pending_deferred_mem_writes[j];
      const std::uint64_t prev_begin = prev.phys_addr;
      const std::uint64_t prev_end =
          prev_begin + (static_cast<std::uint64_t>(prev.word_count) * sizeof(std::uint32_t));
      if (dst_begin < prev_end && prev_begin < dst_end) {
        overlaps_prior = true;
        break;
      }
    }
    if (overlaps_prior) {
      [comp_enc barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageBlit
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }

    const NSUInteger src_off =
        slice.buffer_offset + (static_cast<NSUInteger>(entry.word_offset) * sizeof(std::uint32_t));
    [comp_enc copyFromBuffer:const_ring_buf
                sourceOffset:src_off
                    toBuffer:guest_ram_buf
           destinationOffset:static_cast<NSUInteger>(entry.phys_addr)
                        size:static_cast<NSUInteger>(copy_bytes)];
    NotifyGpuMemoryWriteLocked(entry.phys_addr, static_cast<std::uint32_t>(copy_bytes));
  }

  barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kBlit);
  [comp_enc endEncoding];
  barrier_tracker.EndEncoder();

  pending_deferred_mem_writes.clear();
  pending_deferred_mem_words.clear();
  return true;
}

void Metal4GraphicsSystem::Impl::StartVBlankThread() {
  std::scoped_lock lock(vblank_mutex);
  if (vblank_running) {
    return;
  }
  vblank_stop_requested.store(false, std::memory_order_release);
  vblank_running = true;
  // Use interactive GPU QoS (QOS_CLASS_USER_INTERACTIVE) rather than kBackgroundIo
  // (QOS_CLASS_UTILITY, relative_priority -4) so macOS 27 XNU timer coalescing never stretches
  // 16.67 ms VBlank wakeups into ~150 ms periodic hitch windows.
  vblank_thread = xello::base::SpawnThread(xello::base::ThreadRole::kGpuCommand,
                                           "xello-metal4-vblank", [this]() { VBlankThreadMain(); });
}

void Metal4GraphicsSystem::Impl::StopVBlankThread() noexcept {
  std::thread to_join;
  {
    std::scoped_lock lock(vblank_mutex);
    if (!vblank_running && !vblank_thread.joinable()) {
      return;
    }
    vblank_stop_requested.store(true, std::memory_order_release);
    to_join = std::move(vblank_thread);
    vblank_running = false;
  }
  if (to_join.joinable()) {
    try {
      to_join.join();
    } catch (const std::system_error& err) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "Metal4GraphicsSystem: failed to join VBlank thread: {}", err.what());
    }
  }
}

void Metal4GraphicsSystem::Impl::VBlankThreadMain() {
  mach_timebase_info_data_t tb{};
  (void)::mach_timebase_info(&tb);
  if (tb.numer == 0U || tb.denom == 0U) {
    tb.numer = 1U;
    tb.denom = 1U;
  }
  const auto ns_to_mach = [tb](std::uint64_t ns) noexcept -> std::uint64_t {
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(ns) * tb.denom) / tb.numer);
  };

  const std::uint32_t interval_us = std::max(config.vblank_interval_us, k_min_vblank_interval_us);
  const std::uint64_t interval_ns = (interval_us == default_vblank_interval_us)
                                        ? 16'666'667ULL
                                        : (static_cast<std::uint64_t>(interval_us) * 1000ULL);
  const std::uint64_t interval_mach = std::max<std::uint64_t>(1ULL, ns_to_mach(interval_ns));
  // Sleep in <= 2 ms mach_wait_until slices so StopVBlankThread() joins cleanly within 2 ms
  // while keeping zero XNU condvar timer coalescing and exact 60.0 Hz phase lock.
  constexpr std::uint64_t k_max_slice_ns = 2'000'000ULL;
  const std::uint64_t max_slice_mach = std::max<std::uint64_t>(1ULL, ns_to_mach(k_max_slice_ns));

  std::uint64_t next_tick_mach = ::mach_absolute_time() + interval_mach;

  for (;;) {
    if (vblank_stop_requested.load(std::memory_order_acquire)) {
      return;
    }

    const std::uint64_t now_mach = ::mach_absolute_time();
    if (next_tick_mach > now_mach) {
      const std::uint64_t remaining = next_tick_mach - now_mach;
      const std::uint64_t wake_mach =
          (remaining > max_slice_mach) ? (now_mach + max_slice_mach) : next_tick_mach;
      (void)::mach_wait_until(wake_mach);
      continue;
    }

    vblank_count.fetch_add(1U, std::memory_order_acq_rel);
    vblank_int_status_pending.store(true, std::memory_order_release);
    VBlankCallback cb;
    {
      std::scoped_lock lock(callback_mutex);
      cb = interrupt_callback;
    }
    if (cb) {
      cb(vblank_interrupt_source, 0U);
    }

    const std::uint64_t after_tick = ::mach_absolute_time();
    next_tick_mach += interval_mach;
    if (after_tick > next_tick_mach + (interval_mach * 2ULL)) {
      next_tick_mach = after_tick + interval_mach;
    }
  }
}

Metal4GraphicsSystem::Metal4GraphicsSystem(Metal4GraphicsConfig config)
    : impl_(std::make_unique<Impl>()) {
  EnsureEdramModeCacheRegistered();
  RegisterReadbackModeCVar();
  RegisterHalfPixelOffsetCVar();
  RegisterResolutionScaleCVar();
  RegisterShaderCacheCVars();
  RegisterTextureCacheCVars();
  RegisterMetalFxCVars();
  impl_->config = std::move(config);
  if (impl_->config.readback_mode != ReadbackMode::kAuto) {
    impl_->has_explicit_readback_mode = true;
    impl_->explicit_readback_mode = impl_->config.readback_mode;
  }
  impl_->edram_manager.AttachRovEngine(&impl_->edram_rov_engine, &impl_->barrier_tracker);

  const MetalFxCVarSettings cvar_fx = GetMetalFxCVarSettings();
  impl_->upscaler_mode = ParseUpscalerMode(cvar_fx.upscaler);
  impl_->frame_interpolation_enabled = cvar_fx.frame_interpolation;
  impl_->neural_optical_flow_enabled =
      cvar_fx.neural_optical_flow || impl_->config.metalfx_config.enable_neural_optical_flow;
  impl_->hdr_edr_enabled = cvar_fx.hdr_edr;
  impl_->target_fps =
      (cvar_fx.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(cvar_fx.target_fps);
  impl_->resolution_scale = GetConfiguredResolutionScale();
  impl_->active_layer_config = impl_->config.display_layer_config;
  impl_->active_layer_config.request_hdr_edr = impl_->hdr_edr_enabled;

  // S6-GPU-03: Keep internal eDRAM render targets at native 1x; apply gpu.resolution_scale
  // cleanly in MetalFxPresenter during presentation so viewport/scissor/VPOS/resolves stay 1:1.
  impl_->base_rt_width = std::clamp(impl_->config.default_width, k_min_rt_dim, k_max_rt_dim);
  impl_->base_rt_height = std::clamp(impl_->config.default_height, k_min_rt_dim, k_max_rt_dim);
  impl_->rt_width = impl_->base_rt_width;
  impl_->rt_height = impl_->base_rt_height;
  impl_->edram_rt_width = impl_->base_rt_width;
  impl_->edram_rt_height = impl_->base_rt_height;
  impl_->display_mode.width = impl_->base_rt_width;
  impl_->display_mode.height = impl_->base_rt_height;
}

Metal4GraphicsSystem::~Metal4GraphicsSystem() {
  try {
    Shutdown();
  } catch (...) {
    if (impl_ != nullptr) {
      impl_->initialized.store(false, std::memory_order_release);
    }
  }
}

bool Metal4GraphicsSystem::Initialize(xello::memory::Memory* memory) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_graphics_initialize");

  EnsureEdramModeCacheRegistered();
  RegisterReadbackModeCVar();
  RegisterHalfPixelOffsetCVar();
  RegisterResolutionScaleCVar();
  RegisterShaderCacheCVars();
  RegisterTextureCacheCVars();
  RegisterMetalFxCVars();

  if (impl_->initialized.load(std::memory_order_acquire)) {
    Shutdown();
  }

  Metal4ContextConfig ctx_cfg{};
  ctx_cfg.capture_frame = impl_->config.capture_frame;
  ctx_cfg.capture_output_path = impl_->config.capture_output_path;
  if (impl_->config.constant_ring_bytes > 0U) {
    ctx_cfg.constant_ring_bytes = impl_->config.constant_ring_bytes;
  }
  if (!impl_->context.Initialize(memory, ctx_cfg)) {
    return false;
  }

  PipelineCacheConfig cache_cfg{};
  // macOS 27 MTLCaptureManager does not support capturing render pipeline specialization; when
  // GPU trace capture is active, keep unspecialized/direct PSOs so .gputrace capture succeeds.
  const char* capture_env = std::getenv("METAL_CAPTURE_ENABLED");
  const bool gpu_capture_enabled =
      impl_->config.capture_frame.has_value() || (capture_env != nullptr && capture_env[0] == '1');
  cache_cfg.enable_async_specialization =
      impl_->config.enable_async_specialization && !gpu_capture_enabled;
  cache_cfg.enable_rgb_vfetch_texture_buffers = impl_->config.enable_rgb_vfetch_texture_buffers;
  cache_cfg.title_id = impl_->config.title_id;
  cache_cfg.shader_cache_dir = impl_->config.shader_cache_dir;
  if (!impl_->pipeline_cache.Initialize(&impl_->context, cache_cfg)) {
    impl_->context.Shutdown();
    return false;
  }

  MetalFxPresenterConfig fx_cfg = impl_->config.metalfx_config;
  {
    std::scoped_lock lock(impl_->state_mutex);
    fx_cfg.upscaler_mode = impl_->upscaler_mode;
    fx_cfg.enable_frame_interpolation = impl_->frame_interpolation_enabled;
    fx_cfg.enable_neural_optical_flow = impl_->neural_optical_flow_enabled;
    fx_cfg.enable_hdr_edr = impl_->hdr_edr_enabled;
  }
  if (!impl_->metalfx_presenter.Initialize(&impl_->context, fx_cfg)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "Metal4GraphicsSystem: MetalFxPresenter init failed; continuing without "
                   "MetalFX acceleration");
  }
  if (fx_cfg.enable_neural_optical_flow) {
    impl_->EnsureNeuralOpticalFlowInitialized();
  }

  if (!impl_->edram_manager.Initialize(&impl_->context, memory, impl_->config.edram_config)) {
    impl_->metalfx_presenter.Shutdown();
    impl_->pipeline_cache.Shutdown();
    impl_->context.Shutdown();
    return false;
  }

  if (impl_->config.enable_tier_b_rov) {
    if (!impl_->edram_rov_engine.Initialize(impl_->context, impl_->barrier_tracker,
                                            impl_->config.edram_rov_config, memory)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "Metal4GraphicsSystem: Tier-B EdramRovEngine init failed; continuing with "
                     "Tier-A Native TBDR only");
    } else {
      impl_->edram_manager.AttachRovEngine(&impl_->edram_rov_engine, &impl_->barrier_tracker);
    }
  }

  if (impl_->config.enable_mesh_pipelines) {
    if (!impl_->mesh_pipeline_manager.Initialize(&impl_->context,
                                                 impl_->config.mesh_pipeline_config)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "Metal4GraphicsSystem: MeshPipelineManager init failed ({}); falling back to "
                     "PrimitiveProcessor",
                     impl_->mesh_pipeline_manager.LastError());
    }
  }

  if (!impl_->texture_cache.Initialize(&impl_->context, memory,
                                       impl_->config.texture_cache_config)) {
    impl_->mesh_pipeline_manager.Shutdown();
    impl_->edram_rov_engine.Shutdown();
    impl_->edram_manager.Shutdown();
    impl_->metalfx_presenter.Shutdown();
    impl_->pipeline_cache.Shutdown();
    impl_->context.Shutdown();
    return false;
  }
  impl_->edram_manager.AttachTextureCache(&impl_->texture_cache);
  impl_->edram_rov_engine.AttachTextureCache(&impl_->texture_cache);

  @autoreleasepool {
    impl_->color_attachment_map = [[MTLLogicalToPhysicalColorAttachmentMap alloc] init];
    for (NSUInteger i = 0U; i < 4U; ++i) {
      [impl_->color_attachment_map setPhysicalIndex:i forLogicalIndex:i];
    }

    impl_->rgb_vfetch_desc = [[MTLTextureDescriptor alloc] init];
    impl_->msaa_resolve_pass_desc = [[MTL4RenderPassDescriptor alloc] init];
    impl_->attachmentless_memexport_rp_desc = [[MTL4RenderPassDescriptor alloc] init];
    impl_->attachmentless_memexport_rp_desc.renderTargetWidth = 16U;
    impl_->attachmentless_memexport_rp_desc.renderTargetHeight = 16U;
    impl_->attachmentless_memexport_rp_desc.defaultRasterSampleCount = 1U;
    impl_->attachmentless_memexport_rp_desc.supportColorAttachmentMapping = NO;
    for (std::uint32_t s = 0U; s < Impl::k_vrr_present_slots; ++s) {
      impl_->vrr_present_allocators[s] = [impl_->context.impl()->device newCommandAllocator];
      impl_->vrr_present_cmd_bufs[s] = [impl_->context.impl()->device newCommandBuffer];
      impl_->vrr_present_fences[s] = 0U;
    }
    impl_->vrr_present_next_slot = 0U;
    impl_->vrr_ticks_skipped_busy.store(0U, std::memory_order_relaxed);
    impl_->has_present_snapshot = false;
    impl_->present_snapshot_write_idx = 0U;
    impl_->last_snapshot_slot = 0U;
    impl_->pending_snapshot_slot = Impl::k_present_snapshot_count;
    impl_->snapshot_ready_fence.fill(0U);
    impl_->snapshot_vrr_read_fence.fill(0U);
    impl_->last_snapshot_tex = nil;
    impl_->last_snapshot_meta = Impl::PresentSourceMeta{};
    impl_->vrr_fallback_tex = nil;
    impl_->vrr_fallback_meta = Impl::PresentSourceMeta{};
    {
      std::scoped_lock slock(impl_->state_mutex);
      impl_->resolution_scale = GetConfiguredResolutionScale();
      impl_->rt_width = impl_->base_rt_width;
      impl_->rt_height = impl_->base_rt_height;
      impl_->edram_rt_width = impl_->base_rt_width;
      impl_->edram_rt_height = impl_->base_rt_height;
    }
    impl_->pending_color_clears.reserve(16U);
    impl_->pending_depth_clears.reserve(16U);
    impl_->last_resolved_surfaces.reserve(16U);
    impl_->gpu_sampled_resolve_targets.clear();
    impl_->gpu_sampled_resolve_targets.reserve(64U);
    impl_->pending_deferred_mem_writes.clear();
    impl_->pending_deferred_mem_writes.reserve(64U);
    impl_->pending_deferred_mem_words.clear();
    impl_->pending_deferred_mem_words.reserve(256U);
    impl_->last_gpu_memory_write_fence = 0U;
    impl_->last_deferred_mem_write_fence = 0U;
    impl_->depth_stencil_cache.reserve(64U);
    impl_->converted_indices_scratch.reserve(4096U);
    impl_->rect_records_scratch.reserve(64U);
    impl_->rgb32f_buf_align = std::max<NSUInteger>(
        [impl_->context.impl()->device
            minimumTextureBufferAlignmentForPixelFormat:MTLPixelFormatRGB32Float],
        16U);

    // D3D9-GAP-09: Persistent shared 4 KiB hardware visibility buffer for occlusion queries.
    const std::size_t vis_bytes =
        static_cast<std::size_t>(Impl::k_visibility_slot_count) * sizeof(std::uint64_t);
    const MTLResourceOptions vis_opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    impl_->visibility_result_buffer = [impl_->context.impl()->device newBufferWithLength:vis_bytes
                                                                                 options:vis_opts];
    if (impl_->visibility_result_buffer != nil) {
      impl_->visibility_result_buffer.label = @"Xello-VisibilityResultBuffer";
      impl_->visibility_result_cpu_ptr =
          static_cast<std::uint64_t*>([impl_->visibility_result_buffer contents]);
      std::memset(impl_->visibility_result_cpu_ptr, 0, vis_bytes);
      impl_->context.impl()->AddResidentAllocation(impl_->visibility_result_buffer);
    }
    impl_->viz_query_active = false;
    impl_->active_viz_query_slot = 0U;
    impl_->next_viz_query_slot = 0U;
    impl_->viz_slots_used_this_frame = 0U;
    impl_->zpd_counting_active = false;
    impl_->zpd_running_sample_count = 0U;
    impl_->draws_since_last_zpd = 0U;
    impl_->active_ps_uses_kill = true;
    impl_->active_vs_vfetch0_layout = VFetch0Layout{};
    impl_->ps_uses_kill_by_hash.clear();
    impl_->vs_vfetch0_layout_by_hash.clear();
    impl_->encoder_vis_mode_active = false;
    impl_->encoder_vis_slot = 0U;

    if (!impl_->AllocateRenderTargetsLocked(impl_->rt_width, impl_->rt_height)) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "Metal4GraphicsSystem: failed to allocate offscreen render targets");
      Shutdown();
      return false;
    }

    // Pre-warm default disabled depth-stencil state to guarantee zero first-draw allocation.
    (void)impl_->GetOrCreateDepthStencilStateLocked(RbDepthControl{}, RbStencilRefMask{},
                                                    RbStencilRefMask{});
  }

  impl_->memory = memory;
  impl_->vblank_int_status_pending.store(false, std::memory_order_release);
  impl_->barrier_tracker.Reset();
  impl_->command_processor = std::make_unique<CommandProcessor>(memory, this);

  // Hook Xenos GPU MMIO register window (0x7FC80000, 128 KiB) so guest PPC stores to CP_RB_WPTR
  // (0x7FC80714) wake the PM4 CommandProcessor natively.
  if (impl_->config.enable_mmio_hooks && memory != nullptr && memory->IsInitialized()) {
    auto* self = this;
    const bool ok = memory->mmio_registry().RegisterRange(
        xello::memory::xenos_gpu_mmio_base, xello::memory::xenos_gpu_mmio_size,
        [self](std::uint32_t guest_addr) -> std::uint32_t {
          const std::uint32_t reg_idx = (guest_addr - xello::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return 0U;
          }
          if (reg_idx == RegIndex(Register::kCpRbRptr)) {
            return cp->read_pointer();
          }
          if (reg_idx == RegIndex(Register::kCpRbWptr)) {
            return cp->write_pointer();
          }
          if (reg_idx == k_reg_d1mode_int_status) {
            std::uint32_t val = cp->register_file().Read(reg_idx) & ~k_d1mode_vblank_status_bit;
            if (self->impl_->vblank_int_status_pending.load(std::memory_order_acquire)) {
              val |= k_d1mode_vblank_status_bit;
            }
            return val;
          }
          return cp->register_file().Read(reg_idx);
        },
        [self](std::uint32_t guest_addr, std::uint32_t value) {
          const std::uint32_t reg_idx = (guest_addr - xello::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return;
          }
          if (reg_idx == k_reg_d1mode_int_status) {
            self->impl_->vblank_int_status_pending.store(false, std::memory_order_release);
            cp->WriteRegister(reg_idx, value & ~k_d1mode_vblank_status_bit);
            return;
          }
          cp->WriteRegister(reg_idx, value);
          if (reg_idx == RegIndex(Register::kCpRbWptr)) {
            cp->UpdateWritePointer(value);
          }
        },
        "xenos-gpu-mmio");
    impl_->mmio_registered = ok;
  }

  if (impl_->config.start_command_processor_thread) {
    impl_->command_processor->StartWorkerThread();
  }
  if (impl_->config.enable_vblank_thread) {
    impl_->StartVBlankThread();
  }

  impl_->initialized.store(true, std::memory_order_release);
  return true;
}

void Metal4GraphicsSystem::Shutdown() {
  if (!impl_) {
    return;
  }

  impl_->StopVBlankThread();
  impl_->vblank_int_status_pending.store(false, std::memory_order_release);
  // Stop CAMetalDisplayLink run-loop callbacks BEFORE acquiring render_mutex so an in-flight
  // Main Thread display-link tick cannot deadlock during Shutdown, then detach residency under
  // render_mutex below.
  impl_->presentation_layer_attached.store(false, std::memory_order_release);
  impl_->display_link.SetCallback(nullptr);
  StopDisplayLinkRunLoopInternal(impl_->display_link);

  if (impl_->mmio_registered && impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    (void)impl_->memory->mmio_registry().UnregisterRange(xello::memory::xenos_gpu_mmio_base);
    impl_->mmio_registered = false;
  }

  if (impl_->command_processor != nullptr) {
    impl_->command_processor->StopWorkerThread();
  }

  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsInitialized()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->context.WaitForIdle(5000U);
      const std::uint64_t mtl_alloc_mib =
          (impl_->context.impl() != nullptr && impl_->context.impl()->device != nil)
              ? (static_cast<std::uint64_t>(impl_->context.impl()->device.currentAllocatedSize) /
                 (1024ULL * 1024ULL))
              : 0ULL;
      const TextureCacheStats tc_stats = impl_->texture_cache.Stats();
      const EdramStats ed_stats = impl_->edram_manager.Stats();
      XELLO_LOG_INFO(
          xello::base::LogCategory::kGpu,
          "Metal4GraphicsSystem::Shutdown UMA summary: mtlDeviceAlloc={} MiB, "
          "texCacheResident={} MiB (count={}, evictions={}, staging={} KiB), "
          "edramPrivate={} MiB (surfaces={}, evictions={}), "
          "dmaIndexCache={} KiB (entries={}, hits={}, misses={}), "
          "constRing(flushes={}, drops={}), residencyCount={}",
          mtl_alloc_mib, tc_stats.resident_bytes / (1024ULL * 1024ULL),
          tc_stats.cached_texture_count, tc_stats.lru_evictions,
          tc_stats.staging_buffer_bytes / 1024ULL,
          ed_stats.private_resident_bytes / (1024ULL * 1024ULL),
          ed_stats.private_color_allocations + ed_stats.private_depth_allocations,
          ed_stats.surface_evictions, impl_->dma_index_cache_bytes / 1024ULL,
          impl_->dma_index_cache.size(), impl_->index_cache_hits.load(std::memory_order_relaxed),
          impl_->index_cache_misses.load(std::memory_order_relaxed),
          impl_->constant_ring_flushes.load(std::memory_order_relaxed),
          impl_->constant_ring_drops.load(std::memory_order_relaxed),
          impl_->context.impl() != nullptr
              ? impl_->context.impl()->stat_resident_allocations.load(std::memory_order_relaxed)
              : 0ULL);
    }

    @autoreleasepool {
      impl_->ClearDmaIndexCacheLocked();
      impl_->depth_stencil_cache.clear();
      impl_->last_bound_pso = nil;
      impl_->last_guest_mesh_pso = nil;
      impl_->last_guest_mesh_key = RenderPipelineKey{};
      impl_->last_guest_tess_pso = nil;
      impl_->last_guest_tess_is_line = false;
      impl_->last_guest_tess_key = RenderPipelineKey{};
      impl_->last_bound_dss = nil;
      impl_->active_render_encoder = nil;
      impl_->rgb_vfetch_desc = nil;
      impl_->msaa_resolve_pass_desc = nil;
      impl_->attachmentless_memexport_rp_desc = nil;
      impl_->active_pass_is_attachmentless_memexport = false;
      impl_->color_attachment_map = nil;
      impl_->color_texture = nil;
      if (impl_->visibility_result_buffer != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->visibility_result_buffer);
        impl_->visibility_result_buffer = nil;
      }
      impl_->visibility_result_cpu_ptr = nullptr;
      impl_->viz_query_active = false;
      impl_->zpd_counting_active = false;
      impl_->draws_since_last_zpd = 0U;
      impl_->active_ps_uses_kill = true;
      impl_->active_vs_vfetch0_layout = VFetch0Layout{};
      impl_->ps_uses_kill_by_hash.clear();
      impl_->vs_vfetch0_layout_by_hash.clear();
      impl_->encoder_vis_mode_active = false;
      if (impl_->readback_convert_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->readback_convert_tex);
        impl_->readback_convert_tex = nil;
      }
      if (impl_->readback_bake_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->readback_bake_tex);
        impl_->readback_bake_tex = nil;
      }
      if (impl_->readback_upscale_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->readback_upscale_tex);
        impl_->readback_upscale_tex = nil;
      }
      if (impl_->msaa_resolve_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->msaa_resolve_tex);
        impl_->msaa_resolve_tex = nil;
      }
      if (impl_->metalfx_upscale_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->metalfx_upscale_tex);
        impl_->metalfx_upscale_tex = nil;
      }
      if (impl_->swizzle_bake_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->swizzle_bake_tex);
        impl_->swizzle_bake_tex = nil;
      }
      if (impl_->frame_interp_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->frame_interp_tex);
        impl_->frame_interp_tex = nil;
      }
      if (impl_->neutral_depth_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->neutral_depth_tex);
        impl_->neutral_depth_tex = nil;
      }
      if (impl_->zero_motion_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->zero_motion_tex);
        impl_->zero_motion_tex = nil;
      }
      {
        std::scoped_lock vlock(impl_->vrr_present_mutex);
        for (auto& tex : impl_->vrr_metalfx_upscale_tex) {
          if (tex != nil) {
            impl_->context.impl()->RemoveResidentAllocation(tex);
            tex = nil;
          }
        }
        for (auto& tex : impl_->vrr_swizzle_bake_tex) {
          if (tex != nil) {
            impl_->context.impl()->RemoveResidentAllocation(tex);
            tex = nil;
          }
        }
        for (auto& tex : impl_->vrr_frame_interp_tex) {
          if (tex != nil) {
            impl_->context.impl()->RemoveResidentAllocation(tex);
            tex = nil;
          }
        }
        if (impl_->vrr_neutral_depth_tex != nil) {
          impl_->context.impl()->RemoveResidentAllocation(impl_->vrr_neutral_depth_tex);
          impl_->vrr_neutral_depth_tex = nil;
        }
        if (impl_->vrr_zero_motion_tex != nil) {
          impl_->context.impl()->RemoveResidentAllocation(impl_->vrr_zero_motion_tex);
          impl_->vrr_zero_motion_tex = nil;
        }
        impl_->snapshot_generation = 0U;
        impl_->last_presented_snapshot_gen = 0U;
        impl_->stalled_vrr_ticks_on_same_gen = 0U;
        impl_->real_frame_pending_after_interp = false;
        impl_->interp_history_reset_needed = true;
        impl_->interp_frames_since_reset = 0U;
        impl_->last_interp_width = 0U;
        impl_->last_interp_height = 0U;
        impl_->last_vrr_guest_timestamp_s = 0.0;
        for (auto& snap : impl_->present_snapshot_tex) {
          if (snap != nil) {
            impl_->context.impl()->RemoveResidentAllocation(snap);
            snap = nil;
          }
        }
        impl_->snapshot_ready_fence.fill(0U);
        impl_->snapshot_vrr_read_fence.fill(0U);
        impl_->last_snapshot_slot = 0U;
        impl_->pending_snapshot_slot = Impl::k_present_snapshot_count;
        impl_->last_snapshot_tex = nil;
        impl_->last_snapshot_meta = Impl::PresentSourceMeta{};
        impl_->has_present_snapshot = false;
        impl_->present_snapshot_write_idx = 0U;
        impl_->vrr_fallback_tex = nil;
        impl_->vrr_fallback_meta = Impl::PresentSourceMeta{};
        impl_->vrr_present_cmd_bufs.fill(nil);
        impl_->vrr_present_allocators.fill(nil);
        impl_->vrr_present_fences.fill(0U);
        impl_->vrr_present_next_slot = 0U;
      }
      impl_->last_presented_tex = nil;
      impl_->last_presented_meta = Impl::PresentSourceMeta{};
      impl_->display_link.Detach();
      impl_->last_resolved_surfaces.clear();
      impl_->gpu_sampled_resolve_targets.clear();
      impl_->pending_deferred_mem_writes.clear();
      impl_->pending_deferred_mem_words.clear();
      impl_->last_gpu_memory_write_fence = 0U;
      impl_->last_deferred_mem_write_fence = 0U;
      impl_->last_resolved_color_phys = 0U;
      for (auto& ov : impl_->rgb_vfetch_overflow_buffers) {
        if (ov != nil) {
          impl_->context.impl()->RemoveResidentAllocation(ov);
          ov = nil;
        }
      }
      impl_->rgb_vfetch_overflow_offset = 0U;
      for (auto& rb : impl_->readback_buffers) {
        if (rb != nil) {
          impl_->context.impl()->RemoveResidentAllocation(rb);
          rb = nil;
        }
      }
      impl_->readback_slot_bytes_per_row.fill(0U);
    }
  }

  impl_->command_processor.reset();
  impl_->neural_optical_flow.Shutdown();
  impl_->metalfx_presenter.Shutdown();
  impl_->mesh_pipeline_manager.Shutdown();
  impl_->texture_cache.Shutdown();
  impl_->edram_manager.Shutdown();
  impl_->edram_rov_engine.Shutdown();
  impl_->pipeline_cache.Shutdown();
  impl_->context.Shutdown();

  {
    std::scoped_lock cb_lock(impl_->callback_mutex);
    impl_->interrupt_callback = {};
    impl_->present_callback = {};
  }

  impl_->memory = nullptr;
  impl_->initialized.store(false, std::memory_order_release);
}

bool Metal4GraphicsSystem::InitializeEngines(std::uint32_t gpu_write_back_ptr,
                                             std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->gpu_write_back_ptr = gpu_write_back_ptr;
  }
  return InitializeRingBuffer(rb_base, rb_log2_size);
}

bool Metal4GraphicsSystem::InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  if (impl_->command_processor == nullptr) {
    return false;
  }
  return impl_->command_processor->InitializeRingBuffer(rb_base, rb_log2_size);
}

void Metal4GraphicsSystem::EnableReadPointerWriteBack(std::uint32_t ptr,
                                                      std::uint32_t block_size_log2) {
  if (impl_->command_processor != nullptr) {
    impl_->command_processor->EnableReadPointerWriteBack(ptr, block_size_log2);
  }
}

void Metal4GraphicsSystem::UpdateWritePointer(std::uint32_t wptr) {
  if (impl_->command_processor != nullptr) {
    impl_->command_processor->UpdateWritePointer(wptr);
  }
}

std::uint32_t Metal4GraphicsSystem::GetReadPointer() const noexcept {
  return (impl_->command_processor != nullptr) ? impl_->command_processor->read_pointer() : 0U;
}

SwapEventInfo Metal4GraphicsSystem::LastSwapInfo() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->last_swap_info;
}

SwapSurfaceInfo Metal4GraphicsSystem::LastSwapSurfaceInfo() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->last_swap_surface_info;
}

DisplayMode Metal4GraphicsSystem::GetCurrentDisplayMode() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->display_mode;
}

void Metal4GraphicsSystem::SetDisplayMode(const DisplayMode& mode) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->display_mode = mode;
    if (mode.width > 0U && mode.height > 0U) {
      impl_->base_rt_width = std::clamp(mode.width, k_min_rt_dim, k_max_rt_dim);
      impl_->base_rt_height = std::clamp(mode.height, k_min_rt_dim, k_max_rt_dim);
    }
  }
  if (mode.width > 0U && mode.height > 0U) {
    // S6-GPU-03: Keep internal eDRAM render targets at native 1x; resolution_scale applies in
    // MetalFxPresenter during presentation without shrinking guest viewports/scissors/resolves.
    (void)ResizeRenderTarget(std::clamp(mode.width, k_min_rt_dim, k_max_rt_dim),
                             std::clamp(mode.height, k_min_rt_dim, k_max_rt_dim));
    impl_->SyncLayerDrawableSize();
  }
}

void Metal4GraphicsSystem::SetInterruptCallback(VBlankCallback cb) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->interrupt_callback = std::move(cb);
}

std::uint64_t Metal4GraphicsSystem::swap_count() const noexcept {
  return impl_->swap_count.load(std::memory_order_acquire);
}

std::uint64_t Metal4GraphicsSystem::vblank_count() const noexcept {
  return impl_->vblank_count.load(std::memory_order_acquire);
}

std::string_view Metal4GraphicsSystem::BackendName() const noexcept { return "metal4"; }

void Metal4GraphicsSystem::SetActiveTitleId(std::uint32_t title_id) noexcept {
  impl_->active_title_id.store(title_id, std::memory_order_release);
  std::scoped_lock lock(impl_->state_mutex);
  impl_->config.title_id = title_id;
}

std::uint32_t Metal4GraphicsSystem::ActiveTitleId() const noexcept {
  const std::uint32_t tid = impl_->active_title_id.load(std::memory_order_acquire);
  if (tid != 0U) {
    return tid;
  }
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->config.title_id;
}

bool Metal4GraphicsSystem::FlushShaderArchiveSync() { return FlushTitleShaderArchiveSync(nullptr); }

void Metal4GraphicsSystem::FlushAndWaitForIdle() { (void)WaitUntilIdle(5000U); }

void Metal4GraphicsSystem::SetResolutionScale(std::uint32_t scale) noexcept {
  const std::uint32_t clamped =
      std::clamp<std::uint32_t>(scale, k_min_resolution_scale, k_max_resolution_scale);
  std::uint32_t base_w = 0U;
  std::uint32_t base_h = 0U;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->resolution_scale = clamped;
    base_w = impl_->base_rt_width;
    base_h = impl_->base_rt_height;
  }
  g_cached_resolution_scale.store(clamped, std::memory_order_relaxed);
  try {
    RegisterResolutionScaleCVar();
    (void)xello::base::CVarRegistry::Instance().Set<std::int64_t>(
        k_resolution_scale_cvar_name, static_cast<std::int64_t>(clamped),
        xello::base::CVarSource::kRuntimeOverride);
    // S6-GPU-03 & S7-GPU-02: Preserve native 1x internal eDRAM dimensions; MetalFxPresenter
    // handles 2x/3x and CAMetalLayer.drawableSize tracks the scaled output on the main thread.
    if (impl_->initialized.load(std::memory_order_acquire)) {
      if (impl_->rt_width != base_w || impl_->rt_height != base_h) {
        (void)ResizeRenderTarget(base_w, base_h);
      }
    } else {
      std::scoped_lock rlock(impl_->render_mutex);
      impl_->rt_width = base_w;
      impl_->rt_height = base_h;
      impl_->edram_rt_width = base_w;
      impl_->edram_rt_height = base_h;
    }
    impl_->SyncLayerDrawableSize();
  } catch (...) {
    g_cached_resolution_scale.store(clamped, std::memory_order_relaxed);
    return;
  }
}

std::uint32_t Metal4GraphicsSystem::GetResolutionScale() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->resolution_scale;
}

void Metal4GraphicsSystem::OnShaderLoad(ShaderType type, std::uint32_t /*guest_addr*/,
                                        std::span<const std::uint32_t> ucode_words) {
  if (!impl_->initialized.load(std::memory_order_acquire) || ucode_words.empty()) {
    return;
  }

  impl_->shader_loads.fetch_add(1U, std::memory_order_relaxed);
  CachedShaderFastInfo warm{};
  if (TryLookupWarmShaderInternal(impl_->pipeline_cache, ucode_words, type, &warm)) {
    std::scoped_lock lock(impl_->render_mutex);
    if (type == ShaderType::kVertex) {
      if (impl_->active_vs_hash != warm.ucode_hash) {
        impl_->active_vs_hash = warm.ucode_hash;
        impl_->active_vs_uses_memexport = warm.uses_memexport;
        impl_->active_vs_memexport_info = warm.memexport_info;
        impl_->active_vs_writes_point_size = warm.writes_point_size;
        impl_->active_vs_texture_mask = warm.texture_slot_mask;
        impl_->active_vs_rgb_vfetch_count = warm.rgb_vfetch_count;
        for (std::uint32_t i = 0U; i < warm.rgb_vfetch_count; ++i) {
          impl_->active_vs_rgb_vfetch_bindings[i] = warm.rgb_vfetch_bindings[i];
        }
        auto vfit = impl_->vs_vfetch0_layout_by_hash.find(warm.ucode_hash);
        if (vfit == impl_->vs_vfetch0_layout_by_hash.end()) {
          VFetch0Layout layout{};
          if (const auto md = impl_->pipeline_cache.FindShaderMetadata(warm.ucode_hash);
              md.has_value()) {
            layout = ExtractPrimaryFloatPositionVFetch(*md);
          }
          vfit = impl_->vs_vfetch0_layout_by_hash.emplace(warm.ucode_hash, layout).first;
        }
        impl_->active_vs_vfetch0_layout = vfit->second;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    } else {
      if (impl_->active_ps_hash != warm.ucode_hash) {
        impl_->active_ps_hash = warm.ucode_hash;
        impl_->active_ps_uses_memexport = warm.uses_memexport;
        impl_->active_ps_memexport_info = warm.memexport_info;
        impl_->active_ps_texture_mask = warm.texture_slot_mask;
        impl_->active_ps_color_mask = warm.color_target_mask;
        auto kit = impl_->ps_uses_kill_by_hash.find(warm.ucode_hash);
        if (kit == impl_->ps_uses_kill_by_hash.end()) {
          bool uses_kill = true;
          if (const auto md = impl_->pipeline_cache.FindShaderMetadata(warm.ucode_hash);
              md.has_value()) {
            uses_kill = md->uses_kill;
          }
          kit = impl_->ps_uses_kill_by_hash.emplace(warm.ucode_hash, uses_kill).first;
        }
        impl_->active_ps_uses_kill = kit->second;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    }
    return;
  }

  @autoreleasepool {
    ucode::EmitOptions emit_opts{};
    if (type == ShaderType::kVertex) {
      emit_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    }
    const ShaderCompileResult compiled =
        impl_->pipeline_cache.GetOrCompileShader(ucode_words, type, emit_opts);
    if (!compiled.ok) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "Metal4GraphicsSystem::OnShaderLoad failed for {} shader: {}",
                     type == ShaderType::kVertex ? "vertex" : "pixel", compiled.error_message);
      return;
    }

    std::scoped_lock lock(impl_->render_mutex);
    if (type == ShaderType::kVertex) {
      const VFetch0Layout vf0 = ExtractPrimaryFloatPositionVFetch(compiled.metadata);
      impl_->vs_vfetch0_layout_by_hash[compiled.ucode_hash] = vf0;
      if (impl_->active_vs_hash != compiled.ucode_hash) {
        impl_->active_vs_hash = compiled.ucode_hash;
        impl_->active_vs_uses_memexport =
            compiled.metadata.uses_memexport || compiled.memexport_info.active;
        impl_->active_vs_memexport_info = compiled.memexport_info;
        impl_->active_vs_writes_point_size = compiled.metadata.writes_point_size;
        impl_->active_vs_texture_mask = BuildTextureSlotMask(compiled.metadata);
        const auto vfetch_n = static_cast<std::uint32_t>(std::min<std::size_t>(
            compiled.rgb_vfetch_bindings.size(), impl_->active_vs_rgb_vfetch_bindings.size()));
        impl_->active_vs_rgb_vfetch_count = vfetch_n;
        for (std::uint32_t i = 0U; i < vfetch_n; ++i) {
          impl_->active_vs_rgb_vfetch_bindings[i] = compiled.rgb_vfetch_bindings[i];
        }
        impl_->active_vs_vfetch0_layout = vf0;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    } else {
      impl_->ps_uses_kill_by_hash[compiled.ucode_hash] = compiled.metadata.uses_kill;
      if (impl_->active_ps_hash != compiled.ucode_hash) {
        impl_->active_ps_hash = compiled.ucode_hash;
        impl_->active_ps_uses_memexport =
            compiled.metadata.uses_memexport || compiled.memexport_info.active;
        impl_->active_ps_memexport_info = compiled.memexport_info;
        impl_->active_ps_texture_mask = BuildTextureSlotMask(compiled.metadata);
        impl_->active_ps_color_mask = (compiled.metadata.color_target_mask != 0U)
                                          ? compiled.metadata.color_target_mask
                                          : 0x1U;
        impl_->active_ps_uses_kill = compiled.metadata.uses_kill;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    }
  }
}

void Metal4GraphicsSystem::OnMemoryWrite(std::uint32_t /*physical_addr*/, std::uint64_t /*value*/,
                                         bool /*is_64bit*/, Endian /*endian*/) {
  impl_->memory_writes.fetch_add(1U, std::memory_order_relaxed);
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    // Ensure GPU draws/resolves/memexports encoded in the current frame retire before committing a
    // PM4_MEM_WRITE / PM4_EVENT_WRITE_SHD / PM4_EVENT_WRITE_EXT fence dword, because titles (e.g.
    // MT Framework RE5 / RE:Rev2) poll these fence writes before reusing dynamic ring-buffered
    // vertex/index/texture allocations in guest RAM.
    if (impl_->frame_has_draws || impl_->frame_has_gpu_memory_writes ||
        impl_->frame_has_memexport || !impl_->pending_deferred_mem_writes.empty()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    } else if (impl_->last_gpu_memory_write_fence > impl_->context.CompletedFenceValue()) {
      (void)impl_->context.WaitForFence(impl_->last_gpu_memory_write_fence, 5000U);
    }
  }
}

bool Metal4GraphicsSystem::OnDeferredMemoryWrite(std::uint32_t physical_addr,
                                                 std::span<const std::uint32_t> raw_words,
                                                 Endian endian) {
  if (raw_words.empty() || !impl_->initialized.load(std::memory_order_acquire)) {
    return false;
  }
  const std::uint64_t byte_len =
      static_cast<std::uint64_t>(raw_words.size()) * sizeof(std::uint32_t);
  if (byte_len > xello::memory::physical_ram_size ||
      static_cast<std::uint64_t>(physical_addr) + byte_len > xello::memory::physical_ram_size) {
    return false;
  }

  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->context.HasGuestRamBuffer() ||
      static_cast<std::uint64_t>(physical_addr) + byte_len > impl_->context.GuestRamSizeBytes()) {
    return false;
  }

  const bool has_pending_gpu_work =
      impl_->frame_has_draws || impl_->frame_has_gpu_memory_writes || impl_->frame_has_memexport ||
      !impl_->pending_deferred_mem_writes.empty() ||
      (impl_->last_gpu_memory_write_fence > impl_->context.CompletedFenceValue());
  if (!has_pending_gpu_work) {
    return false;
  }

  impl_->memory_writes.fetch_add(1U, std::memory_order_relaxed);
  const auto word_offset = static_cast<std::uint32_t>(impl_->pending_deferred_mem_words.size());
  for (const std::uint32_t w : raw_words) {
    impl_->pending_deferred_mem_words.push_back(GpuEndianSwap32(w, endian));
  }
  impl_->pending_deferred_mem_writes.push_back(Impl::DeferredMemWriteEntry{
      .phys_addr = physical_addr,
      .word_offset = word_offset,
      .word_count = static_cast<std::uint32_t>(raw_words.size()),
  });
  impl_->frame_has_gpu_memory_writes = true;
  return true;
}

void Metal4GraphicsSystem::OnRingIdle() {
  if (!impl_->initialized.load(std::memory_order_acquire)) {
    return;
  }
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (!impl_->pending_deferred_mem_writes.empty()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    }
  }
}

void Metal4GraphicsSystem::OnEventWrite(std::uint32_t /*event_type*/) {
  impl_->event_writes.fetch_add(1U, std::memory_order_relaxed);
}

void Metal4GraphicsSystem::OnVizQuery(const VizQueryInfo& info) {
  if (!impl_->initialized.load(std::memory_order_acquire)) {
    return;
  }
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->visibility_result_buffer == nil || impl_->visibility_result_cpu_ptr == nullptr) {
      return;
    }

    if (!info.is_end) {
      if (impl_->viz_slots_used_this_frame >= Impl::k_viz_query_slot_pool) {
        (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      }
      const std::uint32_t slot = impl_->next_viz_query_slot;
      impl_->next_viz_query_slot = (slot + 1U) % Impl::k_viz_query_slot_pool;
      ++impl_->viz_slots_used_this_frame;
      impl_->visibility_result_cpu_ptr[slot] = 0ULL;
      impl_->active_viz_query_slot = slot;
      impl_->viz_query_active = true;
      if (impl_->active_render_encoder != nil && impl_->command_processor != nullptr) {
        impl_->SyncVisibilityResultModeLocked(impl_->command_processor->register_file());
      }
      return;
    }

    // End visibility query: disable counting, flush & await GPU completion, and write exact count.
    const std::uint32_t slot = impl_->active_viz_query_slot;
    if (impl_->active_render_encoder != nil && impl_->encoder_vis_mode_active) {
      [impl_->active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                                     offset:0];
      impl_->encoder_vis_mode_active = false;
    }
    impl_->viz_query_active = false;
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);

    const std::uint64_t sample_count = impl_->visibility_result_cpu_ptr[slot];
    impl_->visibility_result_cpu_ptr[slot] = 0ULL;

    std::uint32_t phys_addr = 0U;
    if (impl_->memory != nullptr && impl_->memory->IsInitialized() && info.guest_addr != 0U &&
        CommandProcessor::NormalizePhysicalAddress(info.guest_addr, &phys_addr) &&
        phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
      const auto clamped =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(sample_count, 0x7FFFFFFFULL));
      const std::uint32_t word = pm4_viz_query_done_bit | clamped;
      const std::uint32_t encoded = GpuEndianSwap32(word, info.endian);
      std::memcpy(impl_->memory->TranslatePhysical(phys_addr), &encoded, sizeof(encoded));
      impl_->NotifyGpuMemoryWriteLocked(phys_addr, sizeof(encoded));
      impl_->viz_queries_resolved.fetch_add(1U, std::memory_order_relaxed);
    }
  }
}

bool Metal4GraphicsSystem::HandlesEventWriteZpd() const noexcept {
  return impl_ != nullptr && impl_->initialized.load(std::memory_order_acquire) &&
         impl_->visibility_result_buffer != nil && impl_->visibility_result_cpu_ptr != nullptr &&
         impl_->memory != nullptr && impl_->memory->IsInitialized();
}

void Metal4GraphicsSystem::OnEventWriteZpd(std::uint32_t /*event_type*/, std::uint32_t guest_addr) {
  impl_->event_writes.fetch_add(1U, std::memory_order_relaxed);
  if (!impl_->initialized.load(std::memory_order_acquire)) {
    return;
  }
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->visibility_result_buffer == nil || impl_->visibility_result_cpu_ptr == nullptr) {
      return;
    }

    if (impl_->draws_since_last_zpd > 0U) {
      if (impl_->active_render_encoder != nil && impl_->encoder_vis_mode_active &&
          !impl_->viz_query_active) {
        [impl_->active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                                       offset:0];
        impl_->encoder_vis_mode_active = false;
      }
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->HarvestCompletedZpdSlotLocked();
    } else {
      // Zero ZPD-counted draws were encoded since the last completed GPU drain, so the shared
      // visibility slot has no pending GPU writes; skip the redundant synchronous GPU stall while
      // enabling counting for subsequent draws and writing the exact LE 8-dword report.
      impl_->zpd_zero_draw_skips.fetch_add(1U, std::memory_order_relaxed);
    }
    // Enable hardware counting on subsequent draws so Begin/End ZPD pairs measure exact sample
    // deltas.
    impl_->zpd_counting_active = true;
    if (impl_->active_render_encoder != nil && impl_->command_processor != nullptr) {
      impl_->SyncVisibilityResultModeLocked(impl_->command_processor->register_file());
    }

    std::uint32_t phys_addr = 0U;
    if (impl_->memory == nullptr || !impl_->memory->IsInitialized() || guest_addr == 0U ||
        !CommandProcessor::NormalizePhysicalAddress(guest_addr, &phys_addr) ||
        phys_addr > (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
      return;
    }

    const bool has_full_block =
        phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 32U);
    std::uint8_t* dst_base = impl_->memory->TranslatePhysical(phys_addr);

    // Authentic Xenos PM4_EVENT_WRITE_ZPD writes an 8-dword (32-byte) depth sample count report
    // unconditionally in LITTLE-ENDIAN (`Endian::kNone`):
    //   dwords[0..3] (+0x00..+0x0F): 0 (ZFail / Total / StencilFail; never 0x80000000|count!)
    //   dwords[4]    (+0x10):        ZPass_A 32-bit running sample count (LE)
    //   dwords[5]    (+0x14):        ZPass_B 32-bit running sample count = 0 (LE)
    //   dwords[6..7] (+0x18..+0x1F): 0 (LE)
    // Retail Xbox 360 D3D9 (`D3DQuery_Occlusion`) pre-fills END `+0x10`/`+0x14` with BIG-ENDIAN
    // `0xFFFFFEED`, polls via BE `lwz` until `!(r10 == 0xFFFFFEED && r9 == 0xFFFFFEED)`, then
    // byte-swaps `+0x10`/`+0x14` from LE and loads START `+0x30`/`+0x34` via LE `lwbrx`.
    const auto zpass_u32 = static_cast<std::uint32_t>(impl_->zpd_running_sample_count);
    const std::uint32_t zpass_le = GpuEndianSwap32(zpass_u32, Endian::kNone);
    if (has_full_block) {
      const std::array<std::uint32_t, 8U> report = {0U, 0U, 0U, 0U, zpass_le, 0U, 0U, 0U};
      std::memcpy(dst_base, report.data(), sizeof(report));
      impl_->NotifyGpuMemoryWriteLocked(phys_addr, sizeof(report));
    } else {
      std::memcpy(dst_base, &zpass_le, sizeof(zpass_le));
      impl_->NotifyGpuMemoryWriteLocked(phys_addr, sizeof(zpass_le));
    }
    impl_->zpd_events_resolved.fetch_add(1U, std::memory_order_relaxed);
  }
}

void Metal4GraphicsSystem::OnFlushPendingWork() {
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
  }
}

bool Metal4GraphicsSystem::WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns) {
  const std::uint64_t timeout_ms =
      (timeout_ns == 0U) ? 5000U : std::max<std::uint64_t>(1U, timeout_ns / 1000000ULL);
  return impl_->context.WaitForFence(fence_value, timeout_ms);
}

void Metal4GraphicsSystem::OnInterrupt(std::uint32_t cpu_mask) {
  // CRITICAL DEADLOCK GUARD (e.g., D3DDevice::InsertCallback):
  // Titles emit MEMWR -> PM4_INTERRUPT -> PM4_WAIT_REG_MEM(slot == 0). Ensure any deferred GPU
  // memory writes have committed and retired into zero-copy guest RAM BEFORE invoking the guest
  // interrupt handler, releasing render_mutex prior to cb(...) to avoid any lock inversion.
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->initialized.load(std::memory_order_acquire) &&
        (!impl_->pending_deferred_mem_writes.empty() ||
         impl_->last_deferred_mem_write_fence > impl_->context.CompletedFenceValue())) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    }
  }
  VBlankCallback cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    cb = impl_->interrupt_callback;
  }
  if (cb) {
    cb(swap_interrupt_source, cpu_mask);
  }
}

void Metal4GraphicsSystem::OnInvalidateState(std::uint32_t /*state_mask*/) {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->state_force_rebind = true;
  impl_->pipeline_dirty = true;
}

bool Metal4GraphicsSystem::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

CommandProcessor* Metal4GraphicsSystem::command_processor() noexcept {
  return impl_->command_processor.get();
}

const CommandProcessor* Metal4GraphicsSystem::command_processor() const noexcept {
  return impl_->command_processor.get();
}

Metal4Context* Metal4GraphicsSystem::context() noexcept { return &impl_->context; }

const Metal4Context* Metal4GraphicsSystem::context() const noexcept { return &impl_->context; }

Metal4BarrierTracker* Metal4GraphicsSystem::barrier_tracker() noexcept {
  return &impl_->barrier_tracker;
}

const Metal4BarrierTracker* Metal4GraphicsSystem::barrier_tracker() const noexcept {
  return &impl_->barrier_tracker;
}

PipelineCache* Metal4GraphicsSystem::pipeline_cache() noexcept { return &impl_->pipeline_cache; }

const PipelineCache* Metal4GraphicsSystem::pipeline_cache() const noexcept {
  return &impl_->pipeline_cache;
}

EdramManager* Metal4GraphicsSystem::edram_manager() noexcept { return &impl_->edram_manager; }

const EdramManager* Metal4GraphicsSystem::edram_manager() const noexcept {
  return &impl_->edram_manager;
}

EdramRovEngine* Metal4GraphicsSystem::edram_rov_engine() noexcept {
  return &impl_->edram_rov_engine;
}

const EdramRovEngine* Metal4GraphicsSystem::edram_rov_engine() const noexcept {
  return &impl_->edram_rov_engine;
}

EdramTierPolicy* Metal4GraphicsSystem::edram_tier_policy() noexcept {
  return &impl_->edram_rov_engine.tier_policy();
}

const EdramTierPolicy* Metal4GraphicsSystem::edram_tier_policy() const noexcept {
  return &impl_->edram_rov_engine.tier_policy();
}

MeshPipelineManager* Metal4GraphicsSystem::mesh_pipeline_manager() noexcept {
  return &impl_->mesh_pipeline_manager;
}

const MeshPipelineManager* Metal4GraphicsSystem::mesh_pipeline_manager() const noexcept {
  return &impl_->mesh_pipeline_manager;
}

TextureCache* Metal4GraphicsSystem::texture_cache() noexcept { return &impl_->texture_cache; }

const TextureCache* Metal4GraphicsSystem::texture_cache() const noexcept {
  return &impl_->texture_cache;
}

MetalFxPresenter* Metal4GraphicsSystem::metalfx_presenter() noexcept {
  return &impl_->metalfx_presenter;
}

const MetalFxPresenter* Metal4GraphicsSystem::metalfx_presenter() const noexcept {
  return &impl_->metalfx_presenter;
}

NeuralOpticalFlowEstimator* Metal4GraphicsSystem::neural_optical_flow() noexcept {
  return &impl_->neural_optical_flow;
}

const NeuralOpticalFlowEstimator* Metal4GraphicsSystem::neural_optical_flow() const noexcept {
  return &impl_->neural_optical_flow;
}

Metal4DisplayLink* Metal4GraphicsSystem::display_link() noexcept { return &impl_->display_link; }

const Metal4DisplayLink* Metal4GraphicsSystem::display_link() const noexcept {
  return &impl_->display_link;
}

bool Metal4GraphicsSystem::OpenTitleShaderArchive(std::uint32_t title_id,
                                                  const std::filesystem::path& cache_dir) {
  SetActiveTitleId(title_id);
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    return false;
  }
  std::scoped_lock lock(impl_->render_mutex);
  impl_->EndRenderEncoderLocked();
  const bool ok = impl_->pipeline_cache.OpenTitleArchive(title_id, cache_dir);
  // BUG-10: Reset all cached PSO handles/pointers whenever PipelineCache reloads/reopens a title
  // archive so subsequent draws never bind a stale retired MTLRenderPipelineState.
  impl_->last_bound_pso = nil;
  impl_->last_pipeline_handle = 0U;
  impl_->last_pipeline_key = RenderPipelineKey{};
  impl_->last_guest_mesh_pso = nil;
  impl_->last_guest_mesh_key = RenderPipelineKey{};
  impl_->last_guest_tess_pso = nil;
  impl_->last_guest_tess_is_line = false;
  impl_->last_guest_tess_key = RenderPipelineKey{};
  impl_->pipeline_dirty = true;
  impl_->state_force_rebind = true;
  impl_->argument_tables_dirty = true;
  return ok;
}

bool Metal4GraphicsSystem::FlushTitleShaderArchiveAsync() {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    return false;
  }
  return impl_->pipeline_cache.FlushTitleArchiveAsync();
}

bool Metal4GraphicsSystem::FlushTitleShaderArchiveSync(std::string* error_out) {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    if (error_out != nullptr) {
      *error_out = "Metal4GraphicsSystem is not initialized";
    }
    return false;
  }
  return impl_->pipeline_cache.FlushTitleArchiveSync(error_out);
}

void Metal4GraphicsSystem::SetReadbackMode(ReadbackMode mode) noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->has_explicit_readback_mode = true;
  impl_->explicit_readback_mode = mode;
}

ReadbackMode Metal4GraphicsSystem::GetReadbackMode() const noexcept {
  return impl_->ConfiguredReadbackMode();
}

ReadbackMode Metal4GraphicsSystem::GetEffectiveReadbackMode() const noexcept {
  return impl_->EffectiveReadbackMode();
}

void Metal4GraphicsSystem::SetDepthBounds(float min_bound, float max_bound) noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->depth_bounds_min = std::clamp(min_bound, 0.0F, 1.0F);
  impl_->depth_bounds_max = std::clamp(std::max(impl_->depth_bounds_min, max_bound), 0.0F, 1.0F);
  impl_->depth_bounds_dirty = true;
}

bool Metal4GraphicsSystem::ResizeRenderTarget(std::uint32_t width, std::uint32_t height) {
  bool ok = false;
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (!impl_->context.IsInitialized()) {
      return false;
    }
    if (width == impl_->rt_width && height == impl_->rt_height) {
      ok = true;
    } else {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->pending_color_clears.clear();
      impl_->pending_depth_clears.clear();
      impl_->frame_cleared_color = false;
      impl_->frame_cleared_depth = false;
      impl_->color_dirty_for_readback = false;
      ok = impl_->AllocateRenderTargetsLocked(width, height);
    }
  }
  if (ok) {
    {
      std::scoped_lock slock(impl_->state_mutex);
      impl_->base_rt_width = width;
      impl_->base_rt_height = height;
    }
    impl_->SyncLayerDrawableSize(width, height);
    {
      std::scoped_lock vlock(impl_->vrr_present_mutex);
      impl_->interp_history_reset_needed = true;
      impl_->interp_frames_since_reset = 0U;
      impl_->real_frame_pending_after_interp = false;
    }
    impl_->neural_optical_flow.ResetHistory();
  }
  return ok;
}

std::uint32_t Metal4GraphicsSystem::RenderTargetWidth() const noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->rt_width;
}

std::uint32_t Metal4GraphicsSystem::RenderTargetHeight() const noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->rt_height;
}

void Metal4GraphicsSystem::SetFramePresentCallback(FramePresentCallback callback) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->present_callback = std::move(callback);
}

void Metal4GraphicsSystem::ConfigureFrameCapture(std::optional<std::uint64_t> frame_index,
                                                 const std::filesystem::path& output_path) {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->config.capture_frame = frame_index;
  impl_->config.capture_output_path = output_path;
  impl_->context.ConfigureFrameCapture(frame_index, output_path);
}

bool Metal4GraphicsSystem::WaitUntilIdle(std::uint64_t timeout_ms) {
  bool cp_idle = true;
  if (impl_->command_processor != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      cp_idle = impl_->command_processor->WaitUntilIdle(timeout_ms);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsFrameActive() || !impl_->pending_deferred_mem_writes.empty()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    } else {
      impl_->context.WaitForIdle(timeout_ms);
    }
  }
  return cp_idle;
}

Metal4GraphicsStats Metal4GraphicsSystem::Stats() const noexcept {
  Metal4GraphicsStats stats{};
  {
    std::scoped_lock render_lock(impl_->render_mutex);
    stats.draws_executed = impl_->draws_executed.load(std::memory_order_relaxed);
    stats.indexed_draws_zero_copy = impl_->indexed_draws_zero_copy.load(std::memory_order_relaxed);
    stats.indexed_draws_staged = impl_->indexed_draws_staged.load(std::memory_order_relaxed);
    stats.non_indexed_draws = impl_->non_indexed_draws.load(std::memory_order_relaxed);
    stats.converted_primitive_draws =
        impl_->converted_primitive_draws.load(std::memory_order_relaxed);
    stats.rgb_vfetch_views_stamped =
        impl_->rgb_vfetch_views_stamped.load(std::memory_order_relaxed);
    stats.resolves_executed = impl_->resolves_executed.load(std::memory_order_relaxed);
    stats.swaps_committed = impl_->swaps_committed.load(std::memory_order_relaxed);
    stats.memory_writes = impl_->memory_writes.load(std::memory_order_relaxed);
    stats.event_writes = impl_->event_writes.load(std::memory_order_relaxed);
    stats.viz_queries_resolved = impl_->viz_queries_resolved.load(std::memory_order_relaxed);
    stats.zpd_events_resolved = impl_->zpd_events_resolved.load(std::memory_order_relaxed);
    stats.zpd_zero_draw_skips = impl_->zpd_zero_draw_skips.load(std::memory_order_relaxed);
    stats.front_and_back_culled_draws =
        impl_->front_and_back_culled_draws.load(std::memory_order_relaxed);
    stats.strip_index_promotions = impl_->strip_index_promotions.load(std::memory_order_relaxed);
    stats.constant_ring_flushes = impl_->constant_ring_flushes.load(std::memory_order_relaxed);
    stats.constant_ring_drops = impl_->constant_ring_drops.load(std::memory_order_relaxed);
    stats.index_cache_hits = impl_->index_cache_hits.load(std::memory_order_relaxed);
    stats.index_cache_misses = impl_->index_cache_misses.load(std::memory_order_relaxed);
    stats.shader_loads = impl_->shader_loads.load(std::memory_order_relaxed);
    stats.tier_a_passes = impl_->tier_a_passes.load(std::memory_order_relaxed);
    stats.tier_b_passes = impl_->tier_b_passes.load(std::memory_order_relaxed);
    stats.tier_escalations = impl_->tier_escalations.load(std::memory_order_relaxed);
    stats.tier_deescalations = impl_->tier_deescalations.load(std::memory_order_relaxed);
    stats.mesh_shader_draws = impl_->mesh_shader_draws.load(std::memory_order_relaxed);
    stats.guest_mesh_shader_draws = impl_->guest_mesh_shader_draws.load(std::memory_order_relaxed);
    stats.tess_draws = impl_->tess_draws.load(std::memory_order_relaxed);
    stats.frontbuffer_swaps_presented =
        impl_->frontbuffer_swaps_presented.load(std::memory_order_relaxed);
    stats.memexport_draws = impl_->memexport_draws.load(std::memory_order_relaxed);
    stats.memexport_barriers = impl_->memexport_barriers.load(std::memory_order_relaxed);
    stats.memexport_shared_events = impl_->memexport_shared_events.load(std::memory_order_relaxed);
    stats.context = impl_->context.Stats();
    stats.barriers = impl_->barrier_tracker.Stats();
    stats.pipelines = impl_->pipeline_cache.Stats();
    stats.edram = impl_->edram_manager.Stats();
    stats.edram_rov = impl_->edram_rov_engine.Stats();
    stats.edram_tier_policy = impl_->edram_manager.tier_policy().Stats();
    stats.tier_a_passes = stats.edram_tier_policy.tier_a_passes;
    stats.tier_b_passes = stats.edram_tier_policy.tier_b_passes;
    stats.tier_escalations = stats.edram_tier_policy.escalations_to_tier_b;
    stats.tier_deescalations = stats.edram_tier_policy.deescalations_to_tier_a;
    stats.readback_fast_resolves = impl_->readback_fast_resolves.load(std::memory_order_relaxed);
    stats.readback_full_resolves = impl_->readback_full_resolves.load(std::memory_order_relaxed);
    stats.readback_skipped_resolves =
        impl_->readback_skipped_resolves.load(std::memory_order_relaxed);
    stats.effective_readback_mode = impl_->EffectiveReadbackMode();
    stats.mesh_pipeline = impl_->mesh_pipeline_manager.Stats();
    stats.textures = impl_->texture_cache.Stats();
    stats.metalfx = impl_->metalfx_presenter.Stats();
    stats.display_link = impl_->display_link.Stats();
  }
  const ResolvedDisplayLayerConfig resolved_layer = impl_->display_link.LayerConfig();
  {
    std::scoped_lock lock(impl_->state_mutex);
    stats.upscaler_mode = impl_->upscaler_mode;
    stats.frame_interpolation_enabled = impl_->frame_interpolation_enabled;
    stats.neural_optical_flow_enabled = impl_->neural_optical_flow_enabled;
    stats.hdr_edr_enabled = impl_->hdr_edr_enabled;
    stats.target_fps = impl_->target_fps;
  }
  const NeuralOpticalFlowStats nof_stats = impl_->neural_optical_flow.Stats();
  stats.neural_optical_flow_active =
      stats.neural_optical_flow_enabled && impl_->neural_optical_flow.IsActive();
  stats.metalfx_optical_flow_passes =
      std::max(stats.metalfx.optical_flow_passes_encoded, nof_stats.passes_encoded);
  stats.metalfx_last_optical_flow_gpu_ms = (nof_stats.last_gpu_ms > 0.0)
                                               ? nof_stats.last_gpu_ms
                                               : stats.metalfx.last_optical_flow_gpu_ms;
  stats.hdr_edr_active = resolved_layer.edr_active;
  stats.max_edr_headroom = resolved_layer.effective_max_edr_headroom;
  stats.supports_neural_accelerators = impl_->metalfx_presenter.supports_neural_accelerators();
  stats.layer_attached = impl_->display_link.HasAttachedLayer();
  return stats;
}

std::string_view ModuleName() noexcept {
  (void)xello::memory::ModuleName();
  (void)xello::gpu::ucode::ModuleName();
  return "xello-gpu-metal4";
}

}  // namespace xello::gpu::metal4
