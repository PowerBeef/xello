// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "edram/edram_resolve_types.h"
#include "edram_manager_internal.h"
#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <string_view>

namespace xello::gpu::metal4 {

namespace {

// Xenos R500 PA_SU Setup Unit measures depth slope on its 1/16-pixel subpixel grid.
constexpr float k_xenos_poly_offset_slope_scale = 1.0F / 16.0F;
// Constant offset scale mapping Xenos normalized offset units onto Metal Depth32Float_Stencil8:
//   D24S8  (24-bit fixed UNORM)              -> 2^24 (16,777,216)
//   D24FS8 (20e4 float depth, forward-Z)     -> 2^23 ( 8,388,608)
//   D24FS8 (20e4 float depth, reversed-Z): Metal scales Depth32Float depthBias by 2^(exp(z)-23),
//     shrinking far reversed-Z (z ~ 0.001..0.05) offsets by 32x..1024x relative to Xenos's linear
//     offset. For pure constant offsets (slope_scale == 0), pre-scaling by 2^10 (1024x -> 2^33)
//     and clamping to `finite_offset` yields exact constant bias across [2^-10, 1.0] with zero
//     near-Z over-bias. When slope_scale != 0, clamp stays 0 so grazing-angle slope bias is never
//     clipped, using a bounded 2^6 (64x -> 2^29) compensation factor.
constexpr float k_d24s8_depth_bias_scale = 16777216.0F;
constexpr float k_d24fs8_depth_bias_scale = 8388608.0F;
constexpr float k_d24fs8_reversed_z_const_comp = 1024.0F;
constexpr float k_d24fs8_reversed_z_sloped_comp = 64.0F;
constexpr float k_max_safe_depth_bias = 1.0e30F;

[[nodiscard]] std::uint32_t ColorFormatBytesPerPixel(ColorFormat fmt) noexcept {
  switch (fmt) {
    case ColorFormat::k_8:
    case ColorFormat::k_8_A:
    case ColorFormat::k_8_B:
      return 1U;
    case ColorFormat::k_1_5_5_5:
    case ColorFormat::k_5_6_5:
    case ColorFormat::k_6_5_5:
    case ColorFormat::k_8_8:
    case ColorFormat::k_4_4_4_4:
    case ColorFormat::k_16:
    case ColorFormat::k_16_EXPAND:
    case ColorFormat::k_16_FLOAT:
      return 2U;
    case ColorFormat::k_16_16_16_16:
    case ColorFormat::k_16_16_16_16_EXPAND:
    case ColorFormat::k_16_16_16_16_FLOAT:
    case ColorFormat::k_32_32_FLOAT:
      return 8U;
    case ColorFormat::k_32_32_32_32_FLOAT:
      return 16U;
    default:
      return 4U;
  }
}

struct ResolveSourceRect {
  std::uint32_t x = 0U;
  std::uint32_t y = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
};

[[nodiscard]] ResolveSourceRect ComputeResolveSourceRect(const ResolveInfo& info,
                                                         std::uint32_t rt_width,
                                                         std::uint32_t rt_height,
                                                         std::uint32_t dst_h) noexcept {
  std::int64_t left = 0;
  std::int64_t top = 0;
  auto right = static_cast<std::int64_t>(rt_width);
  auto bottom = static_cast<std::int64_t>(rt_height);

  const bool has_win = (info.window_scissor.right > info.window_scissor.left) &&
                       (info.window_scissor.bottom > info.window_scissor.top);
  if (has_win) {
    const std::int64_t ox = info.window_scissor.window_offset_disable
                                ? 0
                                : static_cast<std::int64_t>(info.window_offset.window_x_offset());
    const std::int64_t oy = info.window_scissor.window_offset_disable
                                ? 0
                                : static_cast<std::int64_t>(info.window_offset.window_y_offset());
    left = std::max<std::int64_t>(left, static_cast<std::int64_t>(info.window_scissor.left) + ox);
    top = std::max<std::int64_t>(top, static_cast<std::int64_t>(info.window_scissor.top) + oy);
    right =
        std::min<std::int64_t>(right, static_cast<std::int64_t>(info.window_scissor.right) + ox);
    bottom =
        std::min<std::int64_t>(bottom, static_cast<std::int64_t>(info.window_scissor.bottom) + oy);
  }

  const bool has_screen = (info.screen_scissor.right > info.screen_scissor.left) &&
                          (info.screen_scissor.bottom > info.screen_scissor.top);
  if (has_screen) {
    left = std::max<std::int64_t>(left, static_cast<std::int64_t>(info.screen_scissor.left));
    top = std::max<std::int64_t>(top, static_cast<std::int64_t>(info.screen_scissor.top));
    right = std::min<std::int64_t>(right, static_cast<std::int64_t>(info.screen_scissor.right));
    bottom = std::min<std::int64_t>(bottom, static_cast<std::int64_t>(info.screen_scissor.bottom));
  }

  left = std::clamp<std::int64_t>(left, 0, static_cast<std::int64_t>(rt_width));
  top = std::clamp<std::int64_t>(top, 0, static_cast<std::int64_t>(rt_height));
  right = std::clamp<std::int64_t>(right, left, static_cast<std::int64_t>(rt_width));
  bottom = std::clamp<std::int64_t>(bottom, top, static_cast<std::int64_t>(rt_height));

  const auto w = static_cast<std::uint32_t>(right - left);
  auto h = static_cast<std::uint32_t>(bottom - top);
  if (dst_h != 0U && h > dst_h) {
    h = dst_h;
  }
  return ResolveSourceRect{
      .x = static_cast<std::uint32_t>(left),
      .y = static_cast<std::uint32_t>(top),
      .width = w,
      .height = h,
  };
}

[[nodiscard]] std::uint32_t ApplyCopyDestSliceOffset(std::uint32_t base_phys,
                                                     const ResolveInfo& info,
                                                     std::uint32_t dest_pitch_pixels,
                                                     std::uint32_t slice_height_pixels,
                                                     std::uint32_t bytes_per_pixel) noexcept {
  if (!info.copy_dest_info.copy_dest_array()) {
    return base_phys & xello::memory::physical_address_mask;
  }
  const std::uint32_t slice = info.copy_dest_info.copy_dest_slice();
  if (slice == 0U || bytes_per_pixel == 0U) {
    return base_phys & xello::memory::physical_address_mask;
  }
  const std::uint32_t aligned_w = xello::base::AlignUp(std::max(dest_pitch_pixels, 1U), 32U);
  const std::uint32_t aligned_h = xello::base::AlignUp(std::max(slice_height_pixels, 1U), 32U);
  const std::uint64_t slice_bytes = xello::base::AlignUp(
      static_cast<std::uint64_t>(aligned_w) * static_cast<std::uint64_t>(aligned_h) *
          static_cast<std::uint64_t>(bytes_per_pixel),
      static_cast<std::uint64_t>(4096U));
  return static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(base_phys) + (static_cast<std::uint64_t>(slice) * slice_bytes)) &
      static_cast<std::uint64_t>(xello::memory::physical_address_mask));
}

}  // namespace

TierADepthBiasParams ComputeTierADepthBias(const RegisterFile& regs) noexcept {
  TierADepthBiasParams out{};
  const PaSuScModeCntl su = regs.pa_su_sc_mode_cntl();
  const DepthRenderTargetFormat depth_fmt = regs.rb_depth_info().depth_format();
  out.depth_format = depth_fmt;

  const bool front_ena = su.poly_offset_front_enable();
  const bool back_ena = su.poly_offset_back_enable();
  if (!front_ena && !back_ena) {
    return out;
  }

  const bool cull_front = su.cull_front();
  const bool cull_back = su.cull_back();
  if (cull_front && cull_back) {
    return out;
  }

  bool use_back = false;
  if (cull_front) {
    if (!back_ena) {
      return out;
    }
    use_back = true;
  } else if (cull_back) {
    if (!front_ena) {
      return out;
    }
    use_back = false;
  } else {
    // CullMode::kNone: prefer front parameters when front offset is enabled; fall back to back.
    use_back = (!front_ena && back_ena);
  }

  const float raw_scale = regs.ReadFloat(use_back ? k_reg_pa_su_poly_offset_back_scale
                                                  : k_reg_pa_su_poly_offset_front_scale);
  const float raw_offset = regs.ReadFloat(use_back ? k_reg_pa_su_poly_offset_back_offset
                                                   : k_reg_pa_su_poly_offset_front_offset);

  const float finite_scale = std::isfinite(raw_scale) ? raw_scale : 0.0F;
  const float finite_offset = std::isfinite(raw_offset) ? raw_offset : 0.0F;

  const RbDepthControl dc = regs.rb_depth_control();
  const CompareFunction z_func = dc.z_func();
  const ViewportState vp = regs.GetViewport();
  const bool reversed_z = (dc.z_enable() && (z_func == CompareFunction::kGreater ||
                                             z_func == CompareFunction::kGreaterEqual)) ||
                          (std::isfinite(vp.z_scale) && vp.z_scale < 0.0F);

  out.enabled = true;
  out.using_back_face = use_back;
  out.reversed_z = reversed_z;
  out.slope_scale = finite_scale * k_xenos_poly_offset_slope_scale;

  if (depth_fmt == DepthRenderTargetFormat::kD24FS8 && reversed_z && finite_offset != 0.0F) {
    const float comp =
        (finite_scale == 0.0F) ? k_d24fs8_reversed_z_const_comp : k_d24fs8_reversed_z_sloped_comp;
    const float scaled = finite_offset * (k_d24fs8_depth_bias_scale * comp);
    out.depth_bias =
        std::isfinite(scaled)
            ? std::clamp(scaled, -k_max_safe_depth_bias, k_max_safe_depth_bias)
            : ((finite_offset > 0.0F) ? k_max_safe_depth_bias : -k_max_safe_depth_bias);
    out.clamp = (finite_scale == 0.0F) ? finite_offset : 0.0F;
  } else {
    const float offset_scale = (depth_fmt == DepthRenderTargetFormat::kD24FS8)
                                   ? k_d24fs8_depth_bias_scale
                                   : k_d24s8_depth_bias_scale;
    out.depth_bias = finite_offset * offset_scale;
    out.clamp = 0.0F;
  }
  return out;
}

EdramManager::EdramManager() : impl_(std::make_unique<Impl>()) {}

EdramManager::~EdramManager() {
  try {
    Shutdown();
  } catch (const std::exception& e) {
    (void)std::fputs("EdramManager::~EdramManager suppressed exception: ", stderr);
    (void)std::fputs(e.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("EdramManager::~EdramManager suppressed unknown exception\n", stderr);
  }
}

bool EdramManager::Initialize(Metal4Context* context, xello::memory::Memory* memory,
                              const EdramManagerConfig& config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_edram_manager_init");

  RegisterEdramModeCVar();

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "EdramManager: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->memory = memory;
    impl_->config = config;
    impl_->own_tier_policy.Reset();
    impl_->live_tier_a_surfaces.clear();
    impl_->stats = EdramManagerStats{};

    id<MTLDevice> device = context->impl()->device;
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-EdramShaderCompiler";
    NSError* comp_err = nil;
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: newCompilerWithDescriptor failed: {}",
                      (comp_err != nil && comp_err.localizedDescription != nil)
                          ? [comp_err.localizedDescription UTF8String]
                          : "unknown");
      Shutdown();
      return false;
    }

    NSArray<NSString*>* required_fns = @[
      @"edram_tile_resolve_color",
      @"edram_tile_resolve_color_rt1",
      @"edram_tile_resolve_color_rt2",
      @"edram_tile_resolve_color_rt3",
      @"edram_resolve_depth_compute",
      @"edram_resolve_depth_msaa_compute",
      @"edram_resolve_depth_buffer_compute",
      @"edram_upload_depth_compute",
    ];
    std::string load_err;
    impl_->resolve_library = LoadBuiltinMetalLibrary(
        device, impl_->compiler, "edram/edram_tile_resolve.metal", required_fns, &load_err);
    if (impl_->resolve_library == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: failed to load edram_tile_resolve.metal: {}", load_err);
      Shutdown();
      return false;
    }

    impl_->depth_resolve_1x_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_compute", @"Xello-DepthResolve1x");
    impl_->depth_resolve_msaa_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_msaa_compute", @"Xello-DepthResolveMSAA");
    impl_->depth_resolve_buf_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_buffer_compute", @"Xello-DepthResolveBuf");
    impl_->depth_upload_pso =
        impl_->BuildComputePso(@"edram_upload_depth_compute", @"Xello-DepthUpload");
    if (impl_->depth_resolve_1x_pso == nil || impl_->depth_resolve_msaa_pso == nil ||
        impl_->depth_resolve_buf_pso == nil || impl_->depth_upload_pso == nil) {
      Shutdown();
      return false;
    }

    impl_->tile_psos.reserve(32U);
    impl_->surface_cache.reserve(32U);
    impl_->live_tier_a_surfaces.reserve(16U);
    impl_->sync_scratch.reserve(16U);
    impl_->sync_row_ranges.reserve(16U);
    impl_->retained_tier_a_surfaces.reserve(16U);
    for (std::size_t si = 0U; si < impl_->render_pass_descs.size(); ++si) {
      MTL4RenderPassDescriptor* rp_slot = [[MTL4RenderPassDescriptor alloc] init];
      rp_slot.supportColorAttachmentMapping = YES;
      const std::uint8_t sc = (si == 2U) ? 4U : ((si == 1U) ? 2U : 1U);
      rp_slot.defaultRasterSampleCount = sc;
      // Pre-program exact Xenos 2x/4x MSAA sample positions once per descriptor slot (slot 0 for
      // 1x never programs custom positions, avoiding macOS 27 4x -> 1x validation assertions).
      if (sc >= 2U && device.areProgrammableSamplePositionsSupported) {
        const MsaaSamples ms = (sc == 4U) ? MsaaSamples::k4X : MsaaSamples::k2X;
        const auto positions = GetXenosMsaaSamplePositions(ms);
        if (positions.size() == sc && positions.size() <= 4U) {
          std::array<MTLSamplePosition, 4U> mtl_positions{};
          for (std::size_t pi = 0U; pi < positions.size(); ++pi) {
            mtl_positions[pi] = MTLSamplePositionMake(positions[pi].x, positions[pi].y);
          }
          [rp_slot setSamplePositions:mtl_positions.data() count:positions.size()];
        }
      }
      impl_->render_pass_descs[si] = rp_slot;
    }
    for (std::size_t si = 0U; si < impl_->msaa_unpack_rp_descs.size(); ++si) {
      MTL4RenderPassDescriptor* mrp = [[MTL4RenderPassDescriptor alloc] init];
      mrp.supportColorAttachmentMapping = NO;
      const MsaaSamples ms = (si == 0U) ? MsaaSamples::k2X : MsaaSamples::k4X;
      const std::uint8_t sc = (si == 0U) ? 2U : 4U;
      mrp.defaultRasterSampleCount = sc;
      if (device.areProgrammableSamplePositionsSupported) {
        const auto positions = GetXenosMsaaSamplePositions(ms);
        if (positions.size() == sc && positions.size() <= 4U) {
          std::array<MTLSamplePosition, 4U> mtl_positions{};
          for (std::size_t pi = 0U; pi < positions.size(); ++pi) {
            mtl_positions[pi] = MTLSamplePositionMake(positions[pi].x, positions[pi].y);
          }
          [mrp setSamplePositions:mtl_positions.data() count:positions.size()];
        }
      }
      impl_->msaa_unpack_rp_descs[si] = mrp;
    }
    for (std::size_t si = 0U; si < impl_->depth_rect_clear_rp_descs.size(); ++si) {
      MTL4RenderPassDescriptor* drp = [[MTL4RenderPassDescriptor alloc] init];
      drp.supportColorAttachmentMapping = NO;
      const std::uint8_t sc = (si == 2U) ? 4U : ((si == 1U) ? 2U : 1U);
      drp.defaultRasterSampleCount = sc;
      impl_->depth_rect_clear_rp_descs[si] = drp;
    }
    impl_->render_pass_desc = impl_->render_pass_descs[0];
    impl_->initialized = true;
    return true;
  }
}

void EdramManager::Shutdown() {
  if (!impl_) {
    return;
  }
  if (impl_->initialized) {
    const EdramTierPolicyStats pstats = impl_->ActiveTierPolicy().Stats();
    if ((pstats.tier_a_passes + pstats.tier_b_passes) > 0U) {
      const EdramRovStats rstats =
          (impl_->rov_engine != nullptr) ? impl_->rov_engine->Stats() : EdramRovStats{};
      std::array<char, 512U> reasons_buf{};
      std::size_t pos = 0U;
      for (std::uint32_t bit = 0U; bit < edram_escalation_reason_bit_count; ++bit) {
        const std::uint64_t cnt = pstats.escalation_reason_counts[bit];
        if (cnt == 0U || pos + 1U >= reasons_buf.size()) {
          continue;
        }
        const std::string_view name = EdramEscalationReasonBitName(bit);
        const int written =
            std::snprintf(reasons_buf.data() + pos, reasons_buf.size() - pos, "%s%.*s=%llu",
                          (pos > 0U) ? ", " : "", static_cast<int>(name.size()), name.data(),
                          static_cast<unsigned long long>(cnt));
        if (written > 0) {
          pos = std::min(pos + static_cast<std::size_t>(written), reasons_buf.size() - 1U);
        }
      }
      const std::string_view reasons_view =
          (pos > 0U) ? std::string_view(reasons_buf.data(), pos) : std::string_view("none");
      XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                     "EdramManager summary: tier_a_passes={} tier_b_passes={} "
                     "escalations_to_tier_b={} tier_a_to_b_transitions={} (mat={}) "
                     "tier_b_to_a_transitions={} (unpack={}) imageblock_cached_passes={} "
                     "direct_rov_passes={} escalation_reasons=[{}]",
                     pstats.tier_a_passes, pstats.tier_b_passes, pstats.escalations_to_tier_b,
                     pstats.tier_a_to_b_transitions, impl_->stats.tier_a_to_b_materializations,
                     pstats.tier_b_to_a_transitions, impl_->stats.tier_b_to_a_unpacks,
                     rstats.imageblock_cached_passes, rstats.direct_rov_passes, reasons_view);
    }
  }
  @autoreleasepool {
    if (impl_->context != nullptr && impl_->context->IsInitialized()) {
      impl_->context->WaitForIdle(5000U);
      for (auto& [key, surf] : impl_->surface_cache) {
        (void)key;
        if (!surf.memoryless && surf.texture != nil) {
          impl_->context->impl()->RetireAllocation(surf.texture, surf.last_used_fence);
        }
        if (surf.stencil_view != nil) {
          impl_->context->impl()->RetireAllocation(surf.stencil_view, surf.last_used_fence);
        }
      }
      if (impl_->depth_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->depth_staging_buf,
                                                 impl_->depth_staging_last_used_fence);
      }
      if (impl_->stencil_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->stencil_staging_buf,
                                                 impl_->depth_staging_last_used_fence);
      }
      if (impl_->color_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->color_staging_buf,
                                                 impl_->color_staging_last_used_fence);
      }
      (void)impl_->context->DrainCompletedRetirements();
    }
    impl_->live_tier_a_surfaces.clear();
    impl_->live_tier_a_tile_mask.fill(0ULL);
    impl_->sync_scratch.clear();
    impl_->sync_row_ranges.clear();
    impl_->retained_tier_a_surfaces.clear();
    impl_->tile_tier_a_owner.fill(nullptr);
    impl_->tile_tier_a_owner_mask.fill(0ULL);
    impl_->surface_cache.clear();
    impl_->stats.memoryless_resident_bytes = 0U;
    impl_->stats.private_resident_bytes = 0U;
    impl_->stats.staging_buffer_bytes = 0U;
    impl_->tile_psos.clear();
    impl_->active_color_textures.fill(nil);
    impl_->active_resolve_textures.fill(nil);
    impl_->active_color_pixel_formats.fill(MTLPixelFormatInvalid);
    impl_->active_depth_texture = nil;
    impl_->active_depth_stencil_view = nil;
    impl_->depth_staging_buf = nil;
    impl_->stencil_staging_buf = nil;
    impl_->depth_staging_pixels = 0U;
    impl_->depth_staging_bytes = 0U;
    impl_->depth_staging_last_used_fence = 0U;
    impl_->depth_staging_last_used_frame = 0U;
    impl_->color_staging_buf = nil;
    impl_->color_staging_bytes = 0U;
    impl_->color_staging_last_used_fence = 0U;
    impl_->color_staging_last_used_frame = 0U;
    impl_->render_pass_desc = nil;
    impl_->render_pass_descs.fill(nil);
    impl_->msaa_unpack_rp_descs.fill(nil);
    impl_->depth_rect_clear_rp_descs.fill(nil);
    impl_->sync_rov_to_tier_a_color_msaa_psos.clear();
    impl_->sync_rov_to_tier_a_color_depth_msaa_psos.clear();
    impl_->sync_rov_to_tier_a_depth_msaa_psos.fill(nil);
    impl_->depth_rect_clear_psos.fill(nil);
    impl_->sync_msaa_depth_write_dss = nil;
    impl_->depth_resolve_1x_pso = nil;
    impl_->depth_resolve_msaa_pso = nil;
    impl_->depth_resolve_buf_pso = nil;
    impl_->depth_upload_pso = nil;
    impl_->sync_tier_a_color_1x_to_rov_pso = nil;
    impl_->sync_tier_a_color_msaa_to_rov_pso = nil;
    impl_->sync_tier_a_depth_buf_to_rov_pso = nil;
    impl_->sync_tier_a_depth_msaa_to_rov_pso = nil;
    impl_->sync_rov_to_tier_a_color_buf_pso = nil;
    impl_->sync_rov_to_tier_a_depth_buf_pso = nil;
    impl_->tier_sync_library = nil;
    impl_->resolve_library = nil;
    impl_->compiler = nil;
    impl_->rov_engine = nullptr;
    impl_->barrier_tracker = nullptr;
    impl_->texture_cache = nullptr;
    impl_->context = nullptr;
    impl_->memory = nullptr;
    impl_->initialized = false;
  }
}

bool EdramManager::IsInitialized() const noexcept { return impl_->initialized; }

void EdramManager::AttachRovEngine(EdramRovEngine* rov_engine,
                                   Metal4BarrierTracker* barrier_tracker) noexcept {
  impl_->rov_engine = rov_engine;
  impl_->barrier_tracker = barrier_tracker;
  // Eagerly pre-warm the 6 Tier-A <-> Tier-B compute sync PSOs plus common 1x/2x depth-rect-clear
  // and 2x MSAA unpack render PSOs at startup instead of compiling them lazily on the first
  // steady-state Tier-B transition or sub-rect clear (>100 ms hitch; Pitfall #44 safe).
  if (rov_engine != nullptr && impl_->initialized) {
    try {
      if (impl_->EnsureTierSyncPipelines()) {
        (void)impl_->GetOrCreateDepthRectClearPso(1U);
        (void)impl_->GetOrCreateDepthRectClearPso(2U);
        (void)impl_->GetOrCreateMsaaDepthUnpackPso(2U);
        constexpr std::array<MTLPixelFormat, 3U> k_common_msaa_fmts = {
            MTLPixelFormatRGBA8Unorm,
            MTLPixelFormatRGB10A2Unorm,
            MTLPixelFormatRGBA16Float,
        };
        for (const MTLPixelFormat fmt : k_common_msaa_fmts) {
          (void)impl_->GetOrCreateMsaaColorUnpackPso(2U, fmt);
          (void)impl_->GetOrCreateMsaaColorDepthUnpackPso(2U, fmt);
        }
      }
    } catch (...) {
      // Non-fatal: reset library handle so EnsureTierSyncPipelines retries cleanly on demand.
      impl_->tier_sync_library = nil;
    }
  }
}

void EdramManager::AttachTextureCache(TextureCache* texture_cache) noexcept {
  impl_->texture_cache = texture_cache;
}

EdramRovEngine* EdramManager::rov_engine() noexcept { return impl_->rov_engine; }

const EdramRovEngine* EdramManager::rov_engine() const noexcept { return impl_->rov_engine; }

EdramTierPolicy& EdramManager::tier_policy() noexcept { return impl_->ActiveTierPolicy(); }

const EdramTierPolicy& EdramManager::tier_policy() const noexcept {
  return impl_->ActiveTierPolicy();
}

EdramActivePassInfo EdramManager::ActivePassInfo() const noexcept { return impl_->active_pass; }

bool EdramManager::HasActiveColorAttachment(std::uint32_t rt_index) const noexcept {
  return rt_index < 4U && impl_->active_color_textures[rt_index] != nil;
}

bool EdramManager::HasActiveDepthAttachment() const noexcept {
  return impl_->active_depth_texture != nil;
}

void EdramManager::ClearSurface(const EdramSurfaceDesc& surface) noexcept {
  impl_->ActiveTierPolicy().NotifyClearSurface(surface);
  if (surface.active && surface.TileCount() > 0U) {
    impl_->ClearLiveTierASurfacesInRange(surface.edram_base, surface.TileCount());
    impl_->SetTileTierAOwner(surface.edram_base, surface.TileCount(), nullptr);
  }
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

void EdramManager::ClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept {
  impl_->ActiveTierPolicy().NotifyClearTiles(tile_begin, tile_count);
  impl_->ClearLiveTierASurfacesInRange(tile_begin, tile_count);
  impl_->SetTileTierAOwner(tile_begin, tile_count, nullptr);
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

void EdramManager::ResetTileTracker() noexcept {
  impl_->ActiveTierPolicy().Reset();
  impl_->live_tier_a_surfaces.clear();
  impl_->live_tier_a_tile_mask.fill(0ULL);
  impl_->tile_tier_a_owner.fill(nullptr);
  impl_->tile_tier_a_owner_mask.fill(0ULL);
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

EdramColorResolveRequest EdramManager::BuildColorResolveRequest(const ResolveInfo& info,
                                                                std::uint32_t rt_width,
                                                                std::uint32_t rt_height) noexcept {
  EdramColorResolveRequest req{};
  req.rt_index = std::min<std::uint32_t>(info.copy_control.copy_src_select(), 3U);

  const std::uint32_t pitch = info.copy_dest_pitch.copy_dest_pitch();
  const std::uint32_t dst_h = info.copy_dest_pitch.copy_dest_height();
  req.dest_pitch_pixels = (pitch != 0U) ? pitch : rt_width;

  const ResolveSourceRect src_rect = ComputeResolveSourceRect(info, rt_width, rt_height, dst_h);
  req.rect_x = src_rect.x;
  req.rect_y = src_rect.y;
  req.rect_width = src_rect.width;
  req.rect_height = src_rect.height;

  req.dest_offset_x = xello::base::ExtractBits(info.copy_dest_pixel_offset, 0U, 16U);
  req.dest_offset_y = xello::base::ExtractBits(info.copy_dest_pixel_offset, 16U, 16U);
  if (req.dest_offset_x >= req.dest_pitch_pixels) {
    req.dest_offset_x = 0U;
  }
  if (pitch != 0U && req.rect_width > (req.dest_pitch_pixels - req.dest_offset_x)) {
    req.rect_width = req.dest_pitch_pixels - req.dest_offset_x;
  }
  req.dest_format = info.copy_dest_info.copy_dest_format();
  req.src_rt_format = info.source_color_info.color_format();
  const std::uint32_t slice_h = (dst_h != 0U) ? dst_h : std::max(rt_height, req.rect_height);
  req.dest_base_bytes =
      ApplyCopyDestSliceOffset(info.copy_dest_base_phys, info, req.dest_pitch_pixels, slice_h,
                               ColorFormatBytesPerPixel(req.dest_format));
  req.endian = info.copy_dest_info.copy_dest_endian();
  req.sample_select = info.copy_control.copy_sample_select();
  req.exp_bias = info.copy_dest_info.copy_dest_exp_bias();
  // On ATI Xenos hardware, all RB_COPY eDRAM resolves write 32x32 tiled guest memory;
  // RB_COPY_DEST_INFO::copy_dest_array selects 2D-tiled (0) vs 3D/array-tiled (1), never linear.
  req.dest_tiled = true;
  req.dest_swap_rb = info.copy_dest_info.copy_dest_swap();
  req.src_pwl_gamma = (req.src_rt_format == ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
  req.dst_pwl_gamma = (req.dest_format == ColorFormat::k_8_8_8_8_GAMMA);
  const std::uint32_t dest_num = info.copy_dest_info.copy_dest_number();
  req.signed_dest = (dest_num == 1U || dest_num == 3U);
  req.integer_dest = (dest_num == 2U || dest_num == 3U);
  // Xenos ColorFormat::k_16*_EXPAND (0x1B..0x1D = D3DFMT_*16F_EXPAND) are IEEE FP16, not signed
  // [-32, 32] fixed-point; signed eDRAM fixed-point is ColorRenderTargetFormat::k_16_16 (4) /
  // k_16_16_16_16 (5) and TextureFormat::k_16_16_EDRAM (0x0D) / k_16_16_16_16_EDRAM (0x15).
  req.edram_expand_32 = false;
  req.clear_edram_after_resolve = info.copy_control.color_clear_enable();
  const std::uint32_t clear_mask = info.copy_control.clear_mask();
  req.clear_write_mask = (clear_mask != 0U) ? static_cast<std::uint8_t>(clear_mask) : 0xFU;
  req.clear_color = UnpackEdramClearColor(info.source_color_info.color_format(), info.clear_color,
                                          info.clear_color_hi);
  return req;
}

EdramDepthTransferRequest EdramManager::BuildDepthResolveRequest(const ResolveInfo& info,
                                                                 std::uint32_t rt_width,
                                                                 std::uint32_t rt_height) noexcept {
  EdramDepthTransferRequest req{};
  req.edram_base = info.source_depth_info.depth_base();
  const std::uint32_t pitch = info.copy_dest_pitch.copy_dest_pitch();
  const std::uint32_t dst_h = info.copy_dest_pitch.copy_dest_height();
  req.guest_pitch_pixels = (pitch != 0U) ? pitch : rt_width;

  const ResolveSourceRect src_rect = ComputeResolveSourceRect(info, rt_width, rt_height, dst_h);
  req.rect_x = src_rect.x;
  req.rect_y = src_rect.y;
  req.rect_width = src_rect.width;
  req.rect_height = src_rect.height;
  const std::uint32_t slice_h = (dst_h != 0U) ? dst_h : std::max(rt_height, req.rect_height);
  req.guest_base_bytes =
      ApplyCopyDestSliceOffset(info.copy_dest_base_phys, info, req.guest_pitch_pixels, slice_h, 4U);
  req.guest_offset_x = xello::base::ExtractBits(info.copy_dest_pixel_offset, 0U, 16U);
  req.guest_offset_y = xello::base::ExtractBits(info.copy_dest_pixel_offset, 16U, 16U);
  if (req.guest_offset_x >= req.guest_pitch_pixels) {
    req.guest_offset_x = 0U;
  }
  if (pitch != 0U && req.rect_width > (req.guest_pitch_pixels - req.guest_offset_x)) {
    req.rect_width = req.guest_pitch_pixels - req.guest_offset_x;
  }
  req.msaa_samples = info.surface_info.msaa_samples();
  req.depth_format = info.source_depth_info.depth_format();
  req.endian = info.copy_dest_info.copy_dest_endian();
  req.sample_select = info.copy_control.copy_sample_select();
  req.guest_tiled = true;
  req.include_stencil = true;
  req.clear_after_resolve = info.copy_control.depth_clear_enable();
  req.clear_depth_value =
      (req.depth_format == DepthRenderTargetFormat::kD24FS8)
          ? Float20e4To32(info.depth_clear_value.depth_clear())
          : (static_cast<float>(info.depth_clear_value.depth_clear()) / 16777215.0F);
  req.clear_stencil_value = info.depth_clear_value.stencil_clear();
  return req;
}

EdramTileTracker& EdramManager::tile_tracker() noexcept {
  return impl_->ActiveTierPolicy().tile_tracker();
}

const EdramTileTracker& EdramManager::tile_tracker() const noexcept {
  return impl_->ActiveTierPolicy().tile_tracker();
}

std::uint64_t EdramManager::MemorylessResidentBytes() const noexcept {
  return impl_->stats.memoryless_resident_bytes;
}

std::uint64_t EdramManager::PrivateResidentBytes() const noexcept {
  return impl_->stats.private_resident_bytes;
}

std::uint64_t EdramManager::StagingBufferBytes() const noexcept {
  return impl_->stats.staging_buffer_bytes;
}

EdramManagerStats EdramManager::Stats() const noexcept {
  EdramManagerStats out = impl_->stats;
  const EdramTierPolicyStats pstats = impl_->ActiveTierPolicy().Stats();
  out.tracker = pstats.tracker;
  out.tier_a_passes = pstats.tier_a_passes;
  out.tier_b_passes = pstats.tier_b_passes;
  out.tier_escalations = pstats.escalations_to_tier_b;
  out.tier_deescalations = pstats.deescalations_to_tier_a;
  return out;
}

void EdramManager::ResetStats() noexcept {
  const std::uint64_t memless_bytes = impl_->stats.memoryless_resident_bytes;
  const std::uint64_t priv_bytes = impl_->stats.private_resident_bytes;
  const std::uint64_t stg_bytes = impl_->stats.staging_buffer_bytes;
  impl_->stats = EdramManagerStats{};
  impl_->stats.memoryless_resident_bytes = memless_bytes;
  impl_->stats.private_resident_bytes = priv_bytes;
  impl_->stats.staging_buffer_bytes = stg_bytes;
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

MTL4RenderPassDescriptor* GetEdramRenderPassDescriptor(const EdramManager& mgr) noexcept {
  return (mgr.impl() != nullptr) ? mgr.impl()->render_pass_desc : nil;
}

id<MTLTexture> GetEdramActiveColorTexture(const EdramManager& mgr,
                                          std::uint32_t rt_index) noexcept {
  if (mgr.impl() == nullptr || rt_index >= 4U) {
    return nil;
  }
  return mgr.impl()->active_color_textures[rt_index];
}

id<MTLTexture> GetEdramActiveDepthTexture(const EdramManager& mgr) noexcept {
  return (mgr.impl() != nullptr) ? mgr.impl()->active_depth_texture : nil;
}

bool DispatchEdramTileColorResolve(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                                   const EdramColorResolveRequest& request,
                                   Metal4BarrierTracker* barrier_tracker) {
  auto* impl = mgr.impl();
  if (impl == nullptr || !impl->initialized || render_enc == nil || impl->context == nullptr ||
      !impl->context->HasGuestRamBuffer() || request.rt_index >= 4U || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  if (impl->active_color_pixel_formats[request.rt_index] == MTLPixelFormatInvalid) {
    return false;
  }

  id<MTLRenderPipelineState> tile_pso = impl->GetOrCreateTileResolvePso(request.rt_index);
  if (tile_pso == nil) {
    return false;
  }

  const std::uint32_t pitch_pixels =
      (request.dest_pitch_pixels != 0U) ? request.dest_pitch_pixels : request.rect_width;

  shaders::EdramTileResolveParams params{};
  params.dest_base_bytes = request.dest_base_bytes & xello::memory::physical_address_mask;
  params.dest_pitch_pixels = pitch_pixels;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.dest_offset_x = request.dest_offset_x;
  params.dest_offset_y = request.dest_offset_y;
  params.dest_format = static_cast<std::uint32_t>(request.dest_format);
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.exp_bias = request.exp_bias;
  params.flags =
      (request.dest_tiled ? shaders::k_edram_resolve_flag_dest_tiled : 0U) |
      (request.dest_swap_rb ? shaders::k_edram_resolve_flag_dest_swap_rb : 0U) |
      (request.src_pwl_gamma ? shaders::k_edram_resolve_flag_src_pwl_gamma : 0U) |
      (request.dst_pwl_gamma ? shaders::k_edram_resolve_flag_dst_pwl_gamma : 0U) |
      (request.clear_edram_after_resolve ? shaders::k_edram_resolve_flag_clear_edram : 0U) |
      (request.signed_dest ? shaders::k_edram_resolve_flag_signed_dest : 0U) |
      (request.edram_expand_32 ? shaders::k_edram_resolve_flag_edram_expand_32 : 0U) |
      (request.integer_dest ? shaders::k_edram_resolve_flag_integer_dest : 0U);
  params.src_rt_format = static_cast<std::uint32_t>(request.src_rt_format);
  params.clear_write_mask = request.clear_write_mask & 0xFU;
  params.reserved = 0U;
  params.clear_color = request.clear_color;

  const ConstantRingSlice param_slice =
      impl->context->AllocateConstants(sizeof(shaders::EdramTileResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4ArgumentTable> tile_tbl = impl->context->impl()->tile_argument_table;
  [tile_tbl setAddress:param_slice.gpu_address atIndex:0];
  [tile_tbl setAddress:impl->context->GuestRamGpuAddress() atIndex:1];

  [render_enc setArgumentTable:tile_tbl atStages:MTLRenderStageTile];
  [render_enc setRenderPipelineState:tile_pso];

  const NSUInteger tw = std::max<NSUInteger>(1U, render_enc.tileWidth);
  const NSUInteger th = std::max<NSUInteger>(1U, render_enc.tileHeight);
  [render_enc dispatchThreadsPerTile:MTLSizeMake(tw, th, 1)];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kTile,
                                 /*resource_aliased=*/true);
    const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
        ResourceDomain::kGuestRam, GpuStage::kTile | GpuStage::kFragment,
        GpuStage::kFragment | GpuStage::kDispatch | GpuStage::kVertex | GpuStage::kBlit,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(render_enc, prod);
  } else {
    [render_enc
        barrierAfterStages:(MTLStageTile | MTLStageFragment)
         beforeQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
         visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
  }

  // Mark resolved guest RAM region dirty + GPU-written so TextureCache bypasses stale CPU CRC32.
  const std::uint32_t bpp = ColorFormatBytesPerPixel(request.dest_format);
  const std::uint32_t eff_p =
      request.dest_tiled ? xello::base::AlignUp(pitch_pixels, 32U) : pitch_pixels;
  const std::uint32_t eff_h =
      request.dest_tiled ? xello::base::AlignUp(request.dest_offset_y + request.rect_height, 32U)
                         : (request.dest_offset_y + request.rect_height);
  const std::uint32_t resolved_bytes = eff_p * eff_h * bpp;
  if (impl->memory != nullptr && impl->memory->IsInitialized()) {
    impl->memory->dirty_tracker().MarkRangeDirty(params.dest_base_bytes, resolved_bytes);
  }
  if (impl->texture_cache != nullptr) {
    impl->texture_cache->MarkGpuWrittenRange(params.dest_base_bytes, resolved_bytes);
  }

  if (request.clear_edram_after_resolve &&
      impl->active_pass_desc.color_targets[request.rt_index].active) {
    mgr.ClearSurface(impl->active_pass_desc.color_targets[request.rt_index]);
  }

  ++impl->stats.tile_resolves_dispatched;
  return true;
}

void ApplyEdramDepthBounds(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                           float min_bound, float max_bound) noexcept {
  if (render_enc == nil) {
    return;
  }
  const float lo = std::clamp(min_bound, 0.0F, 1.0F);
  const float hi = std::clamp(std::max(lo, max_bound), 0.0F, 1.0F);
  [render_enc setDepthTestMinBound:lo maxBound:hi];
  if (mgr.impl() != nullptr) {
    ++mgr.impl()->stats.depth_bounds_applications;
  }
}

void ApplyEdramDepthBias(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                         const TierADepthBiasParams& bias) noexcept {
  if (render_enc == nil) {
    return;
  }
  if (bias.enabled) {
    [render_enc setDepthBias:bias.depth_bias slopeScale:bias.slope_scale clamp:bias.clamp];
  } else {
    [render_enc setDepthBias:0.0F slopeScale:0.0F clamp:0.0F];
  }
  if (mgr.impl() != nullptr) {
    ++mgr.impl()->stats.depth_bias_applications;
  }
}

}  // namespace xello::gpu::metal4
