// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "edram_manager_internal.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace xello::gpu::metal4 {

bool EdramManager::PrepareRenderPass(const EdramRenderPassRequest& request,
                                     EdramActivePassInfo* out_info) {
  if (!impl_->initialized || impl_->context == nullptr || impl_->render_pass_desc == nil) {
    return false;
  }

  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "edram_prepare_render_pass");

  EdramPassDesc eval_desc = request.pass_desc;

  // Ensure at least RT0 is marked active if no color or depth surface was explicitly active.
  bool any_color = false;
  for (const auto& ct : eval_desc.color_targets) {
    if (ct.active) {
      any_color = true;
      break;
    }
  }
  if (!any_color && !eval_desc.depth_target.active) {
    eval_desc.color_targets[0].active = true;
    eval_desc.color_targets[0].edram_base = 0U;
    eval_desc.color_targets[0].pitch_pixels = request.width;
    eval_desc.color_targets[0].height_pixels = request.height;
    eval_desc.color_targets[0].msaa_samples = request.msaa_samples;
    eval_desc.color_targets[0].cleared_before_load = request.clear_color[0];
  }

  EdramTierPolicy& policy = impl_->ActiveTierPolicy();

  // Inspect pre-commit tile residency so we know exactly which Tier-B surfaces need unpack back
  // into Tier-A if this pass transitions Tier-B -> Tier-A.
  std::array<bool, 4U> surface_needs_tier_b_unpack = {false, false, false, false};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    surface_needs_tier_b_unpack[i] = SurfaceHasResidentTierTiles(
        policy.tile_tracker(), eval_desc.color_targets[i], EdramTier::kTierB_BitExactROV);
  }
  const bool depth_needs_tier_b_unpack = SurfaceHasResidentTierTiles(
      policy.tile_tracker(), eval_desc.depth_target, EdramTier::kTierB_BitExactROV);

  // Keep non-cleared 2x/4x MSAA surfaces resident on Tier-B ROV until cleared/resolved so MSAA
  // passes do not ping-pong Tier-B -> (expensive MSAA unpack) -> Tier-A -> (materialize) -> Tier-B
  // every few draws; cleared MSAA passes have `any_needs_tier_b_unpack == false` and de-escalate
  // immediately to Tier-A Native TBDR with zero unpack cost.
  const bool any_needs_tier_b_unpack =
      depth_needs_tier_b_unpack || surface_needs_tier_b_unpack[0] ||
      surface_needs_tier_b_unpack[1] || surface_needs_tier_b_unpack[2] ||
      surface_needs_tier_b_unpack[3];
  const bool rov_available = (impl_->rov_engine != nullptr && impl_->rov_engine->IsInitialized());
  const EdramModeOverride configured_mode = GetConfiguredEdramModeOverride();
  const bool effective_force_tier_a =
      request.force_tier_a || (configured_mode == EdramModeOverride::kTierA);
  // Keep non-cleared 2x/4x MSAA surfaces resident on Tier-B ROV in auto mode without attributing
  // internal auto-retention to EdramEscalationReason::kForcedByProfile / tier_b_forced_by_cvar.
  const bool retain_msaa_on_tier_b = (MsaaSampleCount(request.msaa_samples) > 1U) &&
                                     any_needs_tier_b_unpack && !effective_force_tier_a &&
                                     !request.force_tier_b && rov_available &&
                                     (configured_mode == EdramModeOverride::kAuto);
  const EdramModeOverride mode_override =
      effective_force_tier_a ? EdramModeOverride::kTierA
                             : (request.force_tier_b ? EdramModeOverride::kTierB : configured_mode);

  // Evaluate and commit pass residency through the unified Two-Tier EdramTierPolicy.
  const EdramTierDecision decision =
      policy.BeginRenderPass(eval_desc, mode_override, retain_msaa_on_tier_b);
  EdramEscalationReason reason = decision.escalation_reason;

  // Preserve telemetry-only diagnostics when EdramManagerConfig::force_tier_b_telemetry is set
  // without forcing live Tier-B ROV execution away from Tier-A tests.
  const bool real_tier_b_selected = (decision.selected_tier == EdramTier::kTierB_BitExactROV);
  if (decision.natural_tier == EdramTier::kTierB_BitExactROV || real_tier_b_selected) {
    ++impl_->stats.tier_b_escalation_candidates;
    impl_->stats.seen_escalation_reasons_mask |= static_cast<std::uint32_t>(reason);
  } else if (impl_->config.force_tier_b_telemetry) {
    reason |= EdramEscalationReason::kForcedByProfile;
    ++impl_->stats.tier_b_escalation_candidates;
    impl_->stats.seen_escalation_reasons_mask |= static_cast<std::uint32_t>(reason);
  }

  const EdramTier executed_tier = (real_tier_b_selected && rov_available)
                                      ? EdramTier::kTierB_BitExactROV
                                      : EdramTier::kTierA_NativeTBDR;
  if (real_tier_b_selected && !rov_available) {
    XELLO_LOG_DEBUG(xello::base::LogCategory::kGpu,
                    "EdramManager: Tier-B ROV escalation requested (reason_mask=0x{:03X}), but no "
                    "initialized EdramRovEngine is attached; falling back to Tier-A Native TBDR",
                    static_cast<std::uint32_t>(reason));
  }

  const std::uint32_t width = std::clamp(request.width, k_min_edram_dim, k_max_edram_dim);
  const std::uint32_t height = std::clamp(request.height, k_min_edram_dim, k_max_edram_dim);
  const std::uint8_t sample_count = MsaaSampleCount(request.msaa_samples);

  impl_->active_color_textures.fill(nil);
  impl_->active_resolve_textures.fill(nil);
  impl_->active_color_pixel_formats.fill(MTLPixelFormatInvalid);
  impl_->active_depth_texture = nil;
  impl_->active_depth_stencil_view = nil;

  const std::size_t msaa_slot = (sample_count == 4U) ? 2U : ((sample_count == 2U) ? 1U : 0U);
  MTL4RenderPassDescriptor* rp = impl_->render_pass_descs[msaa_slot];
  impl_->render_pass_desc = rp;
  BarrierRecord transition_barrier{};

  std::uint8_t color_mask = 0U;
  std::uint64_t pass_memoryless_bytes = 0U;
  std::array<ColorRenderTargetFormat, 4U> active_fmts = {
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
  };
  bool color_is_memoryless = false;
  bool depth_is_memoryless = false;

  if (executed_tier == EdramTier::kTierB_BitExactROV) {
    // Live Tier-B Bit-Exact ROV Escalation Dispatch (P0-3):
    // 1. On Tier-A -> Tier-B transition (or partial overlap of a live Tier-A surface), materialize
    //    only the overlapping non-cleared live Tier-A surfaces into the 10 MiB raw eDRAM buffer
    //    with a single MTL4VisibilityOptionDevice | ResourceAlias producer barrier.
    const bool cpu_readback_materialize_all =
        (impl_->rov_engine->raw_edram_cpu_ptr() != nullptr) &&
        (decision.transition == EdramTierTransition::kMaterializeTierAToTierB);
    const bool materialized =
        !impl_->live_tier_a_surfaces.empty() &&
        impl_->MaterializeTierASurfacesToRov(eval_desc, decision, cpu_readback_materialize_all);
    if (materialized) {
      transition_barrier = BarrierRecord{
          .kind = BarrierKind::kProducerQueue,
          .after_stages = GpuStage::kDispatch,
          .before_stages = GpuStage::kFragment | GpuStage::kDispatch,
          .visibility = BarrierVisibility::kDeviceAndAlias,
      };
      ++impl_->stats.tier_transition_barriers;
    } else if (decision.transition == EdramTierTransition::kMaterializeTierAToTierB) {
      transition_barrier = impl_->rov_engine->RecordTierTransitionBarrier(
          EdramTier::kTierA_NativeTBDR, EdramTier::kTierB_BitExactROV, GpuStage::kFragment,
          GpuStage::kFragment);
      ++impl_->stats.tier_transition_barriers;
    }

    // Any tiles claimed by this Tier-B ROV pass are now authoritative in raw_edram; prune
    // overlapping stale Tier-A surface records so a future materialization never replays them.
    for (const auto& sd : eval_desc.color_targets) {
      if (sd.active && sd.TileCount() > 0U) {
        impl_->ClearLiveTierASurfacesInRange(sd.edram_base, sd.TileCount());
        impl_->SetTileTierAOwner(sd.edram_base, sd.TileCount(), nullptr);
      }
    }
    if (eval_desc.depth_target.active && eval_desc.depth_target.TileCount() > 0U) {
      impl_->ClearLiveTierASurfacesInRange(eval_desc.depth_target.edram_base,
                                           eval_desc.depth_target.TileCount());
      impl_->SetTileTierAOwner(eval_desc.depth_target.edram_base,
                               eval_desc.depth_target.TileCount(), nullptr);
    }

    // 2. Dispatch Tier-B ROV compute clears ONLY for surfaces explicitly marked cleared_before_load
    //    so materialized/aliased live tiles are never clobbered. Combine RT0 + Depth into a single
    //    compute dispatch when both clear matching dimensions.
    if (impl_->context->IsFrameActive()) {
      const EdramSurfaceDesc& sd0 = eval_desc.color_targets[0];
      const bool clear_rt0 = sd0.active && sd0.cleared_before_load && request.clear_color[0] &&
                             !request.clear_color_already_in_rov[0];
      const EdramSurfaceDesc& dd = eval_desc.depth_target;
      const bool clear_ds = request.enable_depth_stencil && dd.active && dd.cleared_before_load &&
                            (request.clear_depth || request.clear_stencil) &&
                            !request.clear_depth_already_in_rov;
      const std::uint32_t rt0_w =
          clear_rt0 ? ((sd0.pitch_pixels != 0U) ? std::min(width, sd0.pitch_pixels) : width) : 0U;
      const std::uint32_t rt0_h =
          clear_rt0 ? ((sd0.height_pixels != 0U) ? std::min(height, sd0.height_pixels) : height)
                    : 0U;
      const std::uint32_t ds_w =
          clear_ds ? ((dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width) : 0U;
      const std::uint32_t ds_h =
          clear_ds ? ((dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height) : 0U;
      const bool fuse_rt0_and_ds = clear_rt0 && clear_ds && (rt0_w == ds_w) && (rt0_h == ds_h);

      if (fuse_rt0_and_ds) {
        EdramRovClearRequest both_req{};
        both_req.rect_width = rt0_w;
        both_req.rect_height = rt0_h;
        both_req.msaa_samples = request.msaa_samples;
        both_req.clear_color = true;
        both_req.color_edram_base = sd0.edram_base;
        both_req.color_pitch_tiles = sd0.PitchTiles();
        both_req.color_format = sd0.color_format;
        both_req.color_write_mask = 0xFU;
        both_req.clear_color_value = request.clear_color_values[0];
        both_req.clear_depth = request.clear_depth;
        both_req.clear_stencil = request.clear_stencil;
        both_req.depth_edram_base = dd.edram_base;
        both_req.depth_pitch_tiles = dd.PitchTiles();
        both_req.depth_format = dd.depth_format;
        both_req.clear_depth_value = request.clear_depth_value;
        both_req.clear_stencil_value = request.clear_stencil_value;
        (void)impl_->rov_engine->EncodeRovClear(both_req);
      }

      for (std::uint32_t i = fuse_rt0_and_ds ? 1U : 0U; i < 4U; ++i) {
        const EdramSurfaceDesc& sd = eval_desc.color_targets[i];
        if (sd.active && sd.cleared_before_load && request.clear_color[i] &&
            !request.clear_color_already_in_rov[i]) {
          EdramRovClearRequest creq{};
          creq.rect_width = (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width;
          creq.rect_height = (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height;
          creq.msaa_samples = request.msaa_samples;
          creq.clear_color = true;
          creq.color_edram_base = sd.edram_base;
          creq.color_pitch_tiles = sd.PitchTiles();
          creq.color_format = sd.color_format;
          creq.color_write_mask = 0xFU;
          creq.clear_color_value = request.clear_color_values[i];
          (void)impl_->rov_engine->EncodeRovClear(creq);
        }
      }
      if (clear_ds && !fuse_rt0_and_ds) {
        EdramRovClearRequest dreq{};
        dreq.rect_width = ds_w;
        dreq.rect_height = ds_h;
        dreq.msaa_samples = request.msaa_samples;
        dreq.clear_depth = request.clear_depth;
        dreq.clear_stencil = request.clear_stencil;
        dreq.depth_edram_base = dd.edram_base;
        dreq.depth_pitch_tiles = dd.PitchTiles();
        dreq.depth_format = dd.depth_format;
        dreq.clear_depth_value = request.clear_depth_value;
        dreq.clear_stencil_value = request.clear_stencil_value;
        (void)impl_->rov_engine->EncodeRovClear(dreq);
      }
    }

    // 3. Configure attachmentless Metal 4.1 render pass descriptor for Tier-B ROV execution.
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      MTLRenderPassColorAttachmentDescriptor* att = rp.colorAttachments[i];
      att.texture = nil;
      att.resolveTexture = nil;
      att.loadAction = MTLLoadActionDontCare;
      att.storeAction = MTLStoreActionDontCare;
      const EdramSurfaceDesc& sd = eval_desc.color_targets[i];
      if (sd.active) {
        active_fmts[i] = sd.color_format;
        color_mask |= static_cast<std::uint8_t>(1U << i);
      }
    }
    rp.depthAttachment.texture = nil;
    rp.depthAttachment.loadAction = MTLLoadActionDontCare;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.stencilAttachment.texture = nil;
    rp.stencilAttachment.loadAction = MTLLoadActionDontCare;
    rp.stencilAttachment.storeAction = MTLStoreActionDontCare;

    rp.renderTargetWidth = width;
    rp.renderTargetHeight = height;
    rp.defaultRasterSampleCount = sample_count;
    rp.tileWidth = 0U;
    rp.tileHeight = 0U;
    rp.imageblockSampleLength = 0U;
    rp.supportColorAttachmentMapping = NO;

    XELLO_LOG_DEBUG(xello::base::LogCategory::kGpu,
                    "EdramManager: live Tier-B ROV escalation active (reason=0x{:03X}, "
                    "transition={}, sync_tiles={})",
                    static_cast<std::uint32_t>(reason),
                    static_cast<std::uint32_t>(decision.transition), decision.sync_tile_count);
  } else {
    // Tier-A Native TBDR path.
    const bool any_color_unpack =
        (decision.transition == EdramTierTransition::kUnpackTierBToTierA) &&
        (surface_needs_tier_b_unpack[0] || surface_needs_tier_b_unpack[1] ||
         surface_needs_tier_b_unpack[2] || surface_needs_tier_b_unpack[3]);
    const bool need_depth_unpack =
        (decision.transition == EdramTierTransition::kUnpackTierBToTierA) &&
        depth_needs_tier_b_unpack;

    // Never allocate a memoryless attachment when we must unpack live Tier-B tiles into it.
    const bool use_memoryless_color =
        request.transient_color && impl_->config.prefer_memoryless_transient && !any_color_unpack;
    const bool use_memoryless_depth =
        request.transient_depth && impl_->config.prefer_memoryless_transient && !need_depth_unpack;
    color_is_memoryless = use_memoryless_color;
    depth_is_memoryless = use_memoryless_depth;

    rp.renderTargetWidth = width;
    rp.renderTargetHeight = height;
    rp.defaultRasterSampleCount = sample_count;
    rp.tileWidth = 16U;
    rp.tileHeight = 16U;
    rp.imageblockSampleLength = 0U;
    rp.supportColorAttachmentMapping = YES;

    std::array<bool, 4U> color_first_init = {false, false, false, false};
    bool depth_first_init = false;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      MTLRenderPassColorAttachmentDescriptor* att = rp.colorAttachments[i];
      const EdramSurfaceDesc& surf_desc = eval_desc.color_targets[i];
      if (!surf_desc.active) {
        att.texture = nil;
        att.resolveTexture = nil;
        att.loadAction = MTLLoadActionDontCare;
        att.storeAction = MTLStoreActionDontCare;
        continue;
      }

      const MTLPixelFormat mtl_fmt = MapXenosColorRenderTargetFormat(surf_desc.color_format);
      CachedEdramSurface* surf = impl_->GetOrCreateSurface(
          surf_desc.edram_base, width, height, sample_count, mtl_fmt,
          /*is_depth=*/false, use_memoryless_color, /*attachment_slot=*/i);
      if (surf == nullptr || surf->texture == nil) {
        return false;
      }
      // Metal forbids binding the exact same MTLTexture to multiple color attachments in one pass.
      if (!use_memoryless_color) {
        for (std::uint32_t prev = 0U; prev < i; ++prev) {
          if (impl_->active_color_textures[prev] == surf->texture) {
            surf = impl_->GetOrCreateSurface(
                (surf_desc.edram_base + 512U * (i + 1U)) & (edram_tile_count - 1U), width, height,
                sample_count, mtl_fmt,
                /*is_depth=*/false, /*memoryless=*/false,
                /*attachment_slot=*/i);
            if (surf == nullptr || surf->texture == nil) {
              return false;
            }
            break;
          }
        }
      }

      impl_->active_color_textures[i] = surf->texture;
      impl_->active_color_pixel_formats[i] = mtl_fmt;
      active_fmts[i] = surf_desc.color_format;
      color_mask |= static_cast<std::uint8_t>(1U << i);
      color_first_init[i] = !surf->initialized;
      surf->initialized = true;
      if (surf->memoryless) {
        pass_memoryless_bytes += surf->allocated_bytes;
      } else {
        const std::uint32_t eff_pitch =
            (surf_desc.pitch_pixels != 0U) ? surf_desc.pitch_pixels : width;
        const std::uint32_t eff_h =
            (surf_desc.height_pixels != 0U) ? std::min(height, surf_desc.height_pixels) : height;
        impl_->RecordLiveTierASurface(LiveTierASurfaceRecord{
            .texture = surf->texture,
            .stencil_view = nil,
            .edram_base = surf_desc.edram_base & (edram_tile_count - 1U),
            .tile_count = surf_desc.TileCount(),
            .width = std::min(width, eff_pitch),
            .height = eff_h,
            .pitch_pixels = eff_pitch,
            .msaa_samples = request.msaa_samples,
            .is_depth = false,
            .cleared_before_load = surf_desc.cleared_before_load,
            .color_format = surf_desc.color_format,
            .depth_format = DepthRenderTargetFormat::kD24S8,
        });
      }

      att.texture = surf->texture;
      if (use_memoryless_color) {
        att.loadAction = request.clear_color[i] ? MTLLoadActionClear : MTLLoadActionDontCare;
        if (request.enable_multisample_resolve_target && sample_count > 1U) {
          CachedEdramSurface* res_surf = impl_->GetOrCreateSurface(
              surf_desc.edram_base, width, height, /*sample_count=*/1U, mtl_fmt,
              /*is_depth=*/false, /*memoryless=*/false);
          if (res_surf != nullptr && res_surf->texture != nil) {
            impl_->active_resolve_textures[i] = res_surf->texture;
            att.resolveTexture = res_surf->texture;
            att.storeAction = MTLStoreActionMultisampleResolve;
          } else {
            att.resolveTexture = nil;
            att.storeAction = MTLStoreActionDontCare;
          }
        } else {
          att.resolveTexture = nil;
          att.storeAction = MTLStoreActionDontCare;
        }
      } else {
        const bool preserve_unpacked =
            (decision.transition == EdramTierTransition::kUnpackTierBToTierA) &&
            surface_needs_tier_b_unpack[i];
        att.loadAction =
            (request.clear_color[i] && !preserve_unpacked) ? MTLLoadActionClear : MTLLoadActionLoad;
        att.resolveTexture = nil;
        att.storeAction = MTLStoreActionStore;
      }

      const auto& c = request.clear_color_values[i];
      att.clearColor = MTLClearColorMake(static_cast<double>(c[0]), static_cast<double>(c[1]),
                                         static_cast<double>(c[2]), static_cast<double>(c[3]));
    }

    // Depth/stencil attachment: strictly Apple Silicon MTLPixelFormatDepth32Float_Stencil8.
    if (request.enable_depth_stencil) {
      const std::uint32_t depth_base =
          eval_desc.depth_target.active ? eval_desc.depth_target.edram_base : 0U;
      CachedEdramSurface* ds = impl_->GetOrCreateSurface(depth_base, width, height, sample_count,
                                                         MTLPixelFormatDepth32Float_Stencil8,
                                                         /*is_depth=*/true, use_memoryless_depth);
      if (ds == nullptr || ds->texture == nil) {
        return false;
      }

      impl_->active_depth_texture = ds->texture;
      impl_->active_depth_stencil_view = ds->stencil_view;
      const bool ds_first_init = !ds->initialized;
      depth_first_init = ds_first_init;
      ds->initialized = true;
      if (ds->memoryless) {
        pass_memoryless_bytes += ds->allocated_bytes;
      } else if (eval_desc.depth_target.active) {
        const std::uint32_t eff_dpitch = (eval_desc.depth_target.pitch_pixels != 0U)
                                             ? eval_desc.depth_target.pitch_pixels
                                             : width;
        const std::uint32_t eff_dh = (eval_desc.depth_target.height_pixels != 0U)
                                         ? std::min(height, eval_desc.depth_target.height_pixels)
                                         : height;
        impl_->RecordLiveTierASurface(LiveTierASurfaceRecord{
            .texture = ds->texture,
            .stencil_view = ds->stencil_view,
            .edram_base = depth_base & (edram_tile_count - 1U),
            .tile_count = eval_desc.depth_target.TileCount(),
            .width = std::min(width, eff_dpitch),
            .height = eff_dh,
            .pitch_pixels = eff_dpitch,
            .msaa_samples = request.msaa_samples,
            .is_depth = true,
            .cleared_before_load = eval_desc.depth_target.cleared_before_load,
            .color_format = ColorRenderTargetFormat::k_8_8_8_8,
            .depth_format = eval_desc.depth_target.depth_format,
        });
      }

      rp.depthAttachment.texture = ds->texture;
      rp.depthAttachment.clearDepth = static_cast<double>(request.clear_depth_value);
      rp.stencilAttachment.texture = ds->texture;
      rp.stencilAttachment.clearStencil = request.clear_stencil_value;
      if (use_memoryless_depth) {
        rp.depthAttachment.loadAction =
            request.clear_depth ? MTLLoadActionClear : MTLLoadActionDontCare;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.stencilAttachment.loadAction =
            request.clear_stencil ? MTLLoadActionClear : MTLLoadActionDontCare;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
      } else {
        // Initialize newly allocated private depth textures cleanly on first bind so Metal's
        // zero-initialized memory never rejects standard-Z (kLess/kLessEqual) draws when a prior
        // pass cleared a different depth_base or MSAA sample count.
        const bool do_clear_depth = (request.clear_depth || ds_first_init) && !need_depth_unpack;
        const bool do_clear_stencil =
            (request.clear_stencil || ds_first_init) && !need_depth_unpack;
        rp.depthAttachment.loadAction = do_clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.stencilAttachment.loadAction = do_clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.stencilAttachment.storeAction = MTLStoreActionStore;
      }
    } else {
      rp.depthAttachment.texture = nil;
      rp.depthAttachment.loadAction = MTLLoadActionDontCare;
      rp.depthAttachment.storeAction = MTLStoreActionDontCare;
      rp.stencilAttachment.texture = nil;
      rp.stencilAttachment.loadAction = MTLLoadActionDontCare;
      rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
    }

    // If transitioning Tier-B -> Tier-A with live non-cleared tiles, unpack only the dirty
    // tile-row bands from raw eDRAM into Tier-A targets with a single Device|Alias barrier.
    if (decision.transition == EdramTierTransition::kUnpackTierBToTierA && rov_available) {
      const bool unpacked = impl_->UnpackRovToTierASurfaces(
          eval_desc, decision, surface_needs_tier_b_unpack, need_depth_unpack, color_first_init,
          depth_first_init, width, height);
      if (unpacked) {
        transition_barrier = BarrierRecord{
            .kind = BarrierKind::kProducerQueue,
            .after_stages = (sample_count > 1U) ? GpuStage::kFragment : GpuStage::kBlit,
            .before_stages = GpuStage::kFragment,
            .visibility = BarrierVisibility::kDeviceAndAlias,
        };
        ++impl_->stats.tier_transition_barriers;
      } else {
        transition_barrier = impl_->rov_engine->RecordTierTransitionBarrier(
            EdramTier::kTierB_BitExactROV, EdramTier::kTierA_NativeTBDR, GpuStage::kFragment,
            GpuStage::kFragment);
        ++impl_->stats.tier_transition_barriers;
      }
    }

    // Record exact per-tile Tier-A texture ownership AFTER unpack completes so subsequent
    // partial-row unpacks only skip rows still owned by the exact same Metal texture.
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const EdramSurfaceDesc& sd = eval_desc.color_targets[i];
      if (sd.active && sd.TileCount() > 0U) {
        id<MTLTexture> tex = impl_->active_color_textures[i];
        const void* const owner = (tex != nil && tex.storageMode != MTLStorageModeMemoryless)
                                      ? (__bridge const void*)tex
                                      : nullptr;
        impl_->SetTileTierAOwner(sd.edram_base, sd.TileCount(), owner);
      }
    }
    if (request.enable_depth_stencil && eval_desc.depth_target.active &&
        eval_desc.depth_target.TileCount() > 0U) {
      id<MTLTexture> dtex = impl_->active_depth_texture;
      const void* const owner = (dtex != nil && dtex.storageMode != MTLStorageModeMemoryless)
                                    ? (__bridge const void*)dtex
                                    : nullptr;
      impl_->SetTileTierAOwner(eval_desc.depth_target.edram_base,
                               eval_desc.depth_target.TileCount(), owner);
    }
  }

  // Exact Xenos 2x/4x MSAA sample positions are pre-programmed once per MSAA descriptor slot in
  // Initialize(); slot 0 (1x) never programs custom positions.
  if (sample_count >= 2U &&
      impl_->context->impl()->device.areProgrammableSamplePositionsSupported) {
    ++impl_->stats.msaa_custom_position_passes;
  }

  // Enforce private surface byte-budget LRU & idle staging trim after binding active attachments
  // so retired surfaces from prior frames are evicted even on 100% cache-hit or Tier-B passes.
  impl_->EvictSurfacesIfNeeded(/*reserve_one_slot=*/false);

  const EdramTierPolicyStats pstats = policy.Stats();
  impl_->stats.tracker = pstats.tracker;
  impl_->stats.tier_a_passes = pstats.tier_a_passes;
  impl_->stats.tier_b_passes = pstats.tier_b_passes;
  impl_->stats.tier_escalations = pstats.escalations_to_tier_b;
  impl_->stats.tier_deescalations = pstats.deescalations_to_tier_a;

  impl_->active_pass_desc = eval_desc;
  impl_->active_pass = EdramActivePassInfo{
      .evaluated_tier =
          (decision.natural_tier == EdramTier::kTierB_BitExactROV || real_tier_b_selected)
              ? EdramTier::kTierB_BitExactROV
              : EdramTier::kTierA_NativeTBDR,
      .executed_tier = executed_tier,
      .escalation_reason = reason,
      .tier_transition = decision.transition,
      .tier_transition_barrier = transition_barrier,
      .sync_tile_count = decision.sync_tile_count,
      .width = width,
      .height = height,
      .sample_count = sample_count,
      .color_target_mask = color_mask,
      .color_formats = active_fmts,
      .depth_format = eval_desc.depth_target.depth_format,
      .color_is_memoryless = color_is_memoryless,
      .depth_is_memoryless = depth_is_memoryless,
      .memoryless_allocated_bytes = pass_memoryless_bytes,
  };

  if (out_info != nullptr) {
    *out_info = impl_->active_pass;
  }
  return true;
}

EdramTier EdramManager::PredictRenderPassTier(const EdramPassDesc& pass_desc,
                                              MsaaSamples msaa_samples,
                                              bool force_tier_a) const noexcept {
  if (!impl_->initialized || force_tier_a) {
    return EdramTier::kTierA_NativeTBDR;
  }
  const bool rov_available = (impl_->rov_engine != nullptr && impl_->rov_engine->IsInitialized());
  if (!rov_available) {
    return EdramTier::kTierA_NativeTBDR;
  }
  const EdramModeOverride configured_mode = GetConfiguredEdramModeOverride();
  if (configured_mode == EdramModeOverride::kTierA) {
    return EdramTier::kTierA_NativeTBDR;
  }
  const EdramTierPolicy& policy = impl_->ActiveTierPolicy();
  bool any_needs_tier_b_unpack = SurfaceHasResidentTierTiles(
      policy.tile_tracker(), pass_desc.depth_target, EdramTier::kTierB_BitExactROV);
  for (std::uint32_t i = 0U; i < 4U && !any_needs_tier_b_unpack; ++i) {
    any_needs_tier_b_unpack = SurfaceHasResidentTierTiles(
        policy.tile_tracker(), pass_desc.color_targets[i], EdramTier::kTierB_BitExactROV);
  }
  const bool retain_msaa_on_tier_b = (MsaaSampleCount(msaa_samples) > 1U) &&
                                     any_needs_tier_b_unpack &&
                                     (configured_mode == EdramModeOverride::kAuto);
  const EdramTierDecision eval =
      policy.EvaluateRenderPass(pass_desc, configured_mode, retain_msaa_on_tier_b);
  return eval.selected_tier;
}

bool EdramManager::HasOverlappingLiveTierASurfaces(const EdramPassDesc& pass_desc) const noexcept {
  if (!impl_->initialized || impl_->live_tier_a_surfaces.empty()) {
    return false;
  }
  const auto check_surf = [&](const EdramSurfaceDesc& sd) noexcept -> bool {
    if (!sd.active || sd.cleared_before_load || sd.TileCount() == 0U) {
      return false;
    }
    return EdramTileRangeOverlapsBitmask(impl_->live_tier_a_tile_mask, sd.edram_base,
                                         sd.TileCount());
  };
  for (const auto& ct : pass_desc.color_targets) {
    if (check_surf(ct)) {
      return true;
    }
  }
  return check_surf(pass_desc.depth_target);
}

void EdramManager::RecordInPassRovSurfaceUsage(const EdramPassDesc& pass_desc) noexcept {
  if (!impl_->initialized) {
    return;
  }
  impl_->ActiveTierPolicy().RecordInPassRovSurfaceUsage(pass_desc);
  for (const auto& ct : pass_desc.color_targets) {
    if (ct.active && ct.TileCount() > 0U) {
      impl_->SetTileTierAOwner(ct.edram_base, ct.TileCount(), nullptr);
    }
  }
  if (pass_desc.depth_target.active && pass_desc.depth_target.TileCount() > 0U) {
    impl_->SetTileTierAOwner(pass_desc.depth_target.edram_base, pass_desc.depth_target.TileCount(),
                             nullptr);
  }
}

bool CanContinueActiveRenderPass(const RenderPassContinuationState& active,
                                 const RenderPassContinuationRequest& req) noexcept {
  if (req.req_samples != active.active_sample_count) {
    return false;
  }

  // Attachmentless Tier-B ROV encoder continuation:
  // Zero color/depth Metal attachments are bound (`renderTargetWidth/Height` +
  // `defaultRasterSampleCount` only), and `XelloRovOmParams` supplies dynamic per-draw
  // color/depth bases, formats, write masks, and pitches. Keep the open encoder alive across
  // `depth_active`, `color_mask`, `color_base`/`format`, `depth_base`/`format`, and `pitch`
  // changes whenever:
  //   (a) sample count matches and not a fast-clear remap,
  //   (b) surface pitch & height fit inside the open encoder's canvas bounds,
  //   (c) zero pending color/depth clears conflict with incoming active bases,
  //   (d) zero overlapping live Tier-A surfaces require compute materialization,
  //   (e) ROV is enabled and mode override != kTierA, and
  //   (f) zero overlapping prior ROV writes in THIS encoder used a different pixel->eDRAM mapping
  //       (same `(base, pitch_tiles, is_depth, is_64bpp)` is coherent via
  //       [[raster_order_group(0)]]; disjoint spans have zero overlap; cross-pixel aliases require
  //       a fresh ROV encoder with a legal Metal 4.1 kConsumerQueue barrier per CRIT-03).
  if (active.active_pass_is_rov) {
    if (req.is_fast_clear_remap || !req.rov_enabled ||
        req.mode_override == EdramModeOverride::kTierA) {
      return false;
    }
    const std::uint32_t need_w =
        (req.req_canvas_width != 0U) ? req.req_canvas_width : req.eff_pitch_px;
    const std::uint32_t need_h =
        (req.req_canvas_height != 0U) ? req.req_canvas_height : req.eff_edram_height;
    if (need_w > active.active_canvas_width || need_h > active.active_canvas_height) {
      return false;
    }
    if (req.has_pending_clear_conflict || req.has_overlapping_live_tier_a ||
        req.has_rov_in_pass_layout_alias) {
      return false;
    }
    return true;
  }

  // Tier-A Native TBDR encoder continuation.
  if (req.eff_pitch_px != active.active_pitch_px) {
    return false;
  }
  if (req.is_fast_clear_remap) {
    if (req.eff_edram_height != active.active_edram_height) {
      return false;
    }
  } else if (req.eff_edram_height > active.active_edram_height) {
    return false;
  }
  if (req.has_pending_clear_conflict) {
    return false;
  }

  // Color attachment compatibility:
  // - Open depth-only pass (`active_color_mask == 0`) cannot accept color writes (`color_mask !=
  // 0`).
  // - Open color pass (`active_color_mask != 0`) CAN continue across a Z/stencil-only draw
  //   (`color_mask == 0`, e.g. `EdramMode::kDepthOnly`) as long as a fragment shader is present
  //   (binding `MTLColorWriteMaskNone` on all active RTs) and the depth base does not alias any
  //   bound color attachment base (Z-unit color-clear aliasing must escalate to Tier-B ROV).
  if (active.active_color_mask == 0U && req.color_mask != 0U) {
    return false;
  }
  if (active.active_color_mask != 0U && req.color_mask == 0U) {
    if (!req.has_active_ps) {
      return false;
    }
    if (req.depth_active) {
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if ((active.active_color_mask & (1U << i)) != 0U &&
            active.active_color_bases[i] == req.depth_base) {
          return false;
        }
      }
    }
  } else {
    if ((static_cast<std::uint32_t>(req.color_mask) &
         ~static_cast<std::uint32_t>(active.active_color_mask)) != 0U) {
      return false;
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((req.color_mask & (1U << i)) != 0U) {
        if (CanonicalColorRenderTargetFormatId(req.color_formats[i]) !=
                CanonicalColorRenderTargetFormatId(active.active_color_formats[i]) ||
            req.color_bases[i] != active.active_color_bases[i]) {
          return false;
        }
      }
    }
  }

  // Depth attachment compatibility:
  // - `active_pass_depth_active == true` -> `depth_active == false` DOES NOT break the render pass
  //   (the open encoder keeps its bound depth attachment and binds a no-op MTLDepthStencilState).
  // - `active_pass_depth_active == false` -> `depth_active == true` MUST break so the depth surface
  //   is properly loaded/tracked/cleared.
  if (req.depth_active) {
    if (!active.active_pass_depth_active || req.depth_base != active.active_depth_base ||
        req.depth_format != active.active_depth_format) {
      return false;
    }
  }

  if (req.rov_enabled) {
    if (req.mode_override == EdramModeOverride::kTierB) {
      return false;
    }
    if (req.mode_override == EdramModeOverride::kTierA) {
      return true;
    }
    if (req.dual_source_mrt_conflict) {
      return false;
    }
  }
  return true;
}

std::uint32_t EdramManager::LiveTierASurfaceHeight(std::uint32_t edram_base, bool is_depth,
                                                   std::uint32_t pitch_pixels,
                                                   MsaaSamples msaa_samples) const noexcept {
  if (!impl_->initialized) {
    return 0U;
  }
  std::uint32_t max_h = 0U;
  for (const auto& rec : impl_->live_tier_a_surfaces) {
    if (rec.edram_base == edram_base && rec.is_depth == is_depth &&
        rec.pitch_pixels == pitch_pixels && rec.msaa_samples == msaa_samples) {
      max_h = std::max(max_h, rec.height);
    }
  }
  return max_h;
}

namespace testing {

[[nodiscard]] bool VerifyEdramTileBitmaskHelpersForTest() noexcept {
  struct TestCase {
    std::uint32_t base = 0U;
    std::uint32_t count = 0U;
  };
  constexpr std::array<TestCase, 12U> k_cases = {{
      {.base = 0U, .count = 0U},
      {.base = 0U, .count = 1U},
      {.base = 63U, .count = 1U},
      {.base = 63U, .count = 2U},
      {.base = 0U, .count = 64U},
      {.base = 64U, .count = 128U},
      {.base = 17U, .count = 199U},
      {.base = 1024U, .count = 720U},
      {.base = 2040U, .count = 16U},  // Wraps across tile 2048 -> 0..7
      {.base = 2047U, .count = 65U},  // Wraps across word 31 -> word 0..1
      {.base = 512U, .count = 2048U},
      {.base = 100U, .count = 4096U},
  }};

  const auto make_naive = [](std::uint32_t base, std::uint32_t count) noexcept {
    EdramTileBitmask bits{};
    const std::uint32_t n = std::min(count, edram_tile_count);
    for (std::uint32_t i = 0U; i < n; ++i) {
      const std::uint32_t tile = (base + i) & (edram_tile_count - 1U);
      bits[tile >> 6U] |= (1ULL << (tile & 63U));
    }
    return bits;
  };

  for (const auto& tc : k_cases) {
    EdramTileBitmask fast{};
    SetEdramTileBitmaskRange(fast, tc.base, tc.count);
    const EdramTileBitmask ref = make_naive(tc.base, tc.count);
    if (fast != ref) {
      return false;
    }
    if (!EdramTileRangeContainedInBitmask(fast, tc.base, tc.count)) {
      return false;
    }
    if ((tc.count > 0U) != EdramTileRangeOverlapsBitmask(fast, tc.base, tc.count)) {
      return false;
    }
    ClearEdramTileBitmaskRange(fast, tc.base, tc.count);
    if (fast != EdramTileBitmask{}) {
      return false;
    }
  }

  // Cross-test every pair for overlap & containment equivalence against naive tile-by-tile math.
  for (const auto& a : k_cases) {
    EdramTileBitmask mask_a{};
    SetEdramTileBitmaskRange(mask_a, a.base, a.count);
    for (const auto& b : k_cases) {
      const EdramTileBitmask mask_b = make_naive(b.base, b.count);
      bool naive_overlap = false;
      bool naive_contained = true;
      for (std::size_t w = 0U; w < mask_a.size(); ++w) {
        if ((mask_a[w] & mask_b[w]) != 0ULL) {
          naive_overlap = true;
        }
        if ((~mask_a[w] & mask_b[w]) != 0ULL) {
          naive_contained = false;
        }
      }
      if (EdramTileRangeOverlapsBitmask(mask_a, b.base, b.count) != naive_overlap) {
        return false;
      }
      if (EdramTileRangeContainedInBitmask(mask_a, b.base, b.count) != naive_contained) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace testing

}  // namespace xello::gpu::metal4
