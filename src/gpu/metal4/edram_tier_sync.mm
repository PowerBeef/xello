// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "edram/edram_resolve_types.h"
#include "edram_manager_internal.h"
#include "embedded_edram_tier_sync.h"
#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace xello::gpu::metal4 {

id<MTLComputePipelineState> EdramManager::Impl::BuildComputePsoFromLibrary(id<MTLLibrary> lib,
                                                                           NSString* fn_name,
                                                                           NSString* label) {
  if (lib == nil || compiler == nil) {
    return nil;
  }
  MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
  fn_desc.library = lib;
  fn_desc.name = fn_name;

  MTL4ComputePipelineDescriptor* desc = [[MTL4ComputePipelineDescriptor alloc] init];
  desc.computeFunctionDescriptor = fn_desc;
  desc.label = label;

  NSError* err = nil;
  id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
  if (pso == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "EdramManager: compute PSO '{}' failed: {}",
                    [fn_name UTF8String],
                    (err != nil&& err.localizedDescription != nil)
                        ? [err.localizedDescription UTF8String]
                        : "unknown");
    return nil;
  }
  ++stats.compute_pso_compilations;
  return pso;
}

bool EdramManager::Impl::EnsureTierSyncPipelines() {
  if (tier_sync_library != nil && sync_tier_a_color_1x_to_rov_pso != nil &&
      sync_tier_a_color_msaa_to_rov_pso != nil && sync_tier_a_depth_buf_to_rov_pso != nil &&
      sync_tier_a_depth_msaa_to_rov_pso != nil && sync_rov_to_tier_a_color_buf_pso != nil &&
      sync_rov_to_tier_a_depth_buf_pso != nil) {
    return true;
  }
  if (compiler == nil) {
    return false;
  }
  @autoreleasepool {
    if (tier_sync_library == nil && context != nullptr && context->impl() != nullptr &&
        context->impl()->device != nil) {
      NSArray<NSString*>* required_fns = @[
        @"edram_sync_tier_a_color_1x_to_rov",
        @"edram_sync_tier_a_color_msaa_to_rov",
        @"edram_sync_tier_a_depth_buf_to_rov",
        @"edram_sync_tier_a_depth_msaa_to_rov",
        @"edram_sync_rov_to_tier_a_color_buf",
        @"edram_sync_rov_to_tier_a_depth_buf",
        @"edram_sync_rov_to_tier_a_msaa_vs",
        @"edram_sync_rov_to_tier_a_color_msaa_fs",
        @"edram_sync_rov_to_tier_a_depth_msaa_fs",
        @"edram_sync_rov_to_tier_a_color_depth_msaa_fs",
        @"edram_clear_depth_rect_fs",
      ];
      std::string builtin_err;
      tier_sync_library =
          LoadBuiltinMetalLibrary(context->impl()->device, compiler, "edram/edram_tier_sync.metal",
                                  required_fns, &builtin_err);
    }
    if (tier_sync_library == nil) {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source =
          [[NSString alloc] initWithBytes:embedded_shaders::k_edram_tier_sync_msl.data()
                                   length:embedded_shaders::k_edram_tier_sync_msl.size()
                                 encoding:NSUTF8StringEncoding];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = @"Xello-EdramTierSync";
      NSError* err = nil;
      tier_sync_library = [compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (tier_sync_library == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: failed to compile Tier-A<->Tier-B sync library: {}",
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return false;
      }
    }

    sync_tier_a_color_1x_to_rov_pso = BuildComputePsoFromLibrary(
        tier_sync_library, @"edram_sync_tier_a_color_1x_to_rov", @"Xello-SyncTierAColor1xToRov");
    sync_tier_a_color_msaa_to_rov_pso =
        BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_tier_a_color_msaa_to_rov",
                                   @"Xello-SyncTierAColorMsaaToRov");
    sync_tier_a_depth_buf_to_rov_pso = BuildComputePsoFromLibrary(
        tier_sync_library, @"edram_sync_tier_a_depth_buf_to_rov", @"Xello-SyncTierADepthBufToRov");
    sync_tier_a_depth_msaa_to_rov_pso =
        BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_tier_a_depth_msaa_to_rov",
                                   @"Xello-SyncTierADepthMsaaToRov");
    sync_rov_to_tier_a_color_buf_pso = BuildComputePsoFromLibrary(
        tier_sync_library, @"edram_sync_rov_to_tier_a_color_buf", @"Xello-SyncRovToTierAColorBuf");
    sync_rov_to_tier_a_depth_buf_pso = BuildComputePsoFromLibrary(
        tier_sync_library, @"edram_sync_rov_to_tier_a_depth_buf", @"Xello-SyncRovToTierADepthBuf");

    if (sync_msaa_depth_write_dss == nil && context != nullptr && context->impl()->device != nil) {
      MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
      dsd.depthCompareFunction = MTLCompareFunctionAlways;
      dsd.depthWriteEnabled = YES;
      MTLStencilDescriptor* sd = [[MTLStencilDescriptor alloc] init];
      sd.stencilCompareFunction = MTLCompareFunctionAlways;
      sd.stencilFailureOperation = MTLStencilOperationKeep;
      sd.depthFailureOperation = MTLStencilOperationKeep;
      sd.depthStencilPassOperation = MTLStencilOperationReplace;
      sd.readMask = 0xFFU;
      sd.writeMask = 0xFFU;
      dsd.frontFaceStencil = sd;
      dsd.backFaceStencil = sd;
      dsd.label = @"Xello-SyncRovToTierAMsaaDepthDSS";
      sync_msaa_depth_write_dss = [context->impl()->device newDepthStencilStateWithDescriptor:dsd];
    }

    return sync_tier_a_color_1x_to_rov_pso != nil && sync_tier_a_color_msaa_to_rov_pso != nil &&
           sync_tier_a_depth_buf_to_rov_pso != nil && sync_tier_a_depth_msaa_to_rov_pso != nil &&
           sync_rov_to_tier_a_color_buf_pso != nil && sync_rov_to_tier_a_depth_buf_pso != nil;
  }
}

id<MTLRenderPipelineState> EdramManager::Impl::GetOrCreateMsaaColorUnpackPso(
    std::uint8_t sample_count, MTLPixelFormat fmt) {
  const std::uint32_t key = (static_cast<std::uint32_t>(sample_count) << 24U) |
                            (static_cast<std::uint32_t>(fmt) & 0xFFFFFFU);
  if (const auto it = sync_rov_to_tier_a_color_msaa_psos.find(key);
      it != sync_rov_to_tier_a_color_msaa_psos.end()) {
    return it->second;
  }
  if (tier_sync_library == nil || compiler == nil) {
    return nil;
  }
  @autoreleasepool {
    MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    vs_fn.library = tier_sync_library;
    vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

    MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    fs_fn.library = tier_sync_library;
    fs_fn.name = @"edram_sync_rov_to_tier_a_color_msaa_fs";

    MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
    desc.vertexFunctionDescriptor = vs_fn;
    desc.fragmentFunctionDescriptor = fs_fn;
    desc.rasterizationEnabled = YES;
    desc.rasterSampleCount = sample_count;
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    desc.colorAttachments[0].pixelFormat = fmt;
    desc.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
    desc.label = [NSString stringWithFormat:@"Xello-SyncRovToTierAColorMsaa-%ux-%u", sample_count,
                                            static_cast<unsigned>(fmt)];

    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: MSAA color unpack PSO ({}x) failed: {}", sample_count,
                      (err != nil && err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    sync_rov_to_tier_a_color_msaa_psos.emplace(key, pso);
    return pso;
  }
}

id<MTLRenderPipelineState> EdramManager::Impl::GetOrCreateMsaaColorDepthUnpackPso(
    std::uint8_t sample_count, MTLPixelFormat fmt) {
  const std::uint32_t key = (static_cast<std::uint32_t>(sample_count) << 24U) |
                            (static_cast<std::uint32_t>(fmt) & 0xFFFFFFU);
  if (const auto it = sync_rov_to_tier_a_color_depth_msaa_psos.find(key);
      it != sync_rov_to_tier_a_color_depth_msaa_psos.end()) {
    return it->second;
  }
  if (tier_sync_library == nil || compiler == nil) {
    return nil;
  }
  @autoreleasepool {
    MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    vs_fn.library = tier_sync_library;
    vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

    MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    fs_fn.library = tier_sync_library;
    fs_fn.name = @"edram_sync_rov_to_tier_a_color_depth_msaa_fs";

    MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
    desc.vertexFunctionDescriptor = vs_fn;
    desc.fragmentFunctionDescriptor = fs_fn;
    desc.rasterizationEnabled = YES;
    desc.rasterSampleCount = sample_count;
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    desc.colorAttachments[0].pixelFormat = fmt;
    desc.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
    desc.label = [NSString stringWithFormat:@"Xello-SyncRovToTierAColorDepthMsaa-%ux-%u",
                                            sample_count, static_cast<unsigned>(fmt)];

    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: MSAA color+depth unpack PSO ({}x) failed: {}", sample_count,
                      (err != nil && err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    sync_rov_to_tier_a_color_depth_msaa_psos.emplace(key, pso);
    return pso;
  }
}

id<MTLRenderPipelineState> EdramManager::Impl::GetOrCreateMsaaDepthUnpackPso(
    std::uint8_t sample_count) {
  const std::size_t slot = (sample_count >= 4U) ? 1U : 0U;
  if (sync_rov_to_tier_a_depth_msaa_psos[slot] != nil) {
    return sync_rov_to_tier_a_depth_msaa_psos[slot];
  }
  if (tier_sync_library == nil || compiler == nil) {
    return nil;
  }
  @autoreleasepool {
    MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    vs_fn.library = tier_sync_library;
    vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

    MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    fs_fn.library = tier_sync_library;
    fs_fn.name = @"edram_sync_rov_to_tier_a_depth_msaa_fs";

    MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
    desc.vertexFunctionDescriptor = vs_fn;
    desc.fragmentFunctionDescriptor = fs_fn;
    desc.rasterizationEnabled = YES;
    desc.rasterSampleCount = sample_count;
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    desc.label = [NSString stringWithFormat:@"Xello-SyncRovToTierADepthMsaa-%ux", sample_count];

    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: MSAA depth unpack PSO ({}x) failed: {}", sample_count,
                      (err != nil && err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    sync_rov_to_tier_a_depth_msaa_psos[slot] = pso;
    return pso;
  }
}

id<MTLRenderPipelineState> EdramManager::Impl::GetOrCreateDepthRectClearPso(
    std::uint8_t sample_count) {
  const std::size_t slot = (sample_count >= 4U) ? 2U : ((sample_count == 2U) ? 1U : 0U);
  if (depth_rect_clear_psos[slot] != nil) {
    return depth_rect_clear_psos[slot];
  }
  if (!EnsureTierSyncPipelines() || tier_sync_library == nil || compiler == nil) {
    return nil;
  }
  @autoreleasepool {
    MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    vs_fn.library = tier_sync_library;
    vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

    MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    fs_fn.library = tier_sync_library;
    fs_fn.name = @"edram_clear_depth_rect_fs";

    MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
    desc.vertexFunctionDescriptor = vs_fn;
    desc.fragmentFunctionDescriptor = fs_fn;
    desc.rasterizationEnabled = YES;
    desc.rasterSampleCount = sample_count;
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    desc.label = [NSString stringWithFormat:@"Xello-EdramDepthRectClear-%ux", sample_count];

    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: depth rect clear PSO ({}x) failed: {}", sample_count,
                      (err != nil && err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    depth_rect_clear_psos[slot] = pso;
    return pso;
  }
}

bool EdramManager::Impl::ClearDepthTextureRect(id<MTLTexture> depth_tex, std::uint32_t rect_x,
                                               std::uint32_t rect_y, std::uint32_t rect_width,
                                               std::uint32_t rect_height, float clear_depth_value,
                                               std::uint8_t clear_stencil_value,
                                               Metal4BarrierTracker* barrier_tracker) {
  if (depth_tex == nil || depth_tex.storageMode == MTLStorageModeMemoryless || context == nullptr ||
      !context->IsFrameActive()) {
    return false;
  }
  const auto tex_w = static_cast<std::uint32_t>(depth_tex.width);
  const auto tex_h = static_cast<std::uint32_t>(depth_tex.height);
  if (rect_x >= tex_w || rect_y >= tex_h || rect_width == 0U || rect_height == 0U) {
    return false;
  }
  const std::uint32_t eff_w = std::min(rect_width, tex_w - rect_x);
  const std::uint32_t eff_h = std::min(rect_height, tex_h - rect_y);
  const auto sc = static_cast<std::uint8_t>(std::max<NSUInteger>(1U, depth_tex.sampleCount));
  const std::size_t slot = (sc >= 4U) ? 2U : ((sc == 2U) ? 1U : 0U);
  id<MTLRenderPipelineState> pso = GetOrCreateDepthRectClearPso(sc);
  MTL4RenderPassDescriptor* rp = depth_rect_clear_rp_descs[slot];
  if (pso == nil || rp == nil || sync_msaa_depth_write_dss == nil) {
    return false;
  }

  EdramDepthRectClearParams params{};
  params.clear_depth = clear_depth_value;
  params.clear_stencil = static_cast<std::uint32_t>(clear_stencil_value);
  const ConstantRingSlice param_slice =
      context->AllocateConstants(sizeof(EdramDepthRectClearParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  rp.colorAttachments[0].texture = nil;
  rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
  rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
  rp.depthAttachment.texture = depth_tex;
  rp.depthAttachment.loadAction = MTLLoadActionLoad;
  rp.depthAttachment.storeAction = MTLStoreActionStore;
  rp.stencilAttachment.texture = depth_tex;
  rp.stencilAttachment.loadAction = MTLLoadActionLoad;
  rp.stencilAttachment.storeAction = MTLStoreActionStore;
  rp.renderTargetWidth = tex_w;
  rp.renderTargetHeight = tex_h;
  rp.defaultRasterSampleCount = sc;

  id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
  id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:rp];
  rp.depthAttachment.texture = nil;
  rp.stencilAttachment.texture = nil;
  if (renc == nil) {
    return false;
  }
  renc.label = @"Xello-EdramSubRectDepthClear";
  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kRender);
    (void)EmitReadBarriersOnEncoder(renc, barrier_tracker, ResourceDomain::kRenderTarget,
                                    GpuStage::kFragment, /*aliased_read=*/false);
  } else {
    [renc barrierAfterQueueStages:(MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                     beforeStages:MTLStageFragment
                visibilityOptions:MTL4VisibilityOptionDevice];
  }

  id<MTL4ArgumentTable> fs_tbl = context->impl()->fragment_argument_table;
  [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
  [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
  [renc setRenderPipelineState:pso];
  [renc setDepthStencilState:sync_msaa_depth_write_dss];
  [renc setStencilReferenceValue:clear_stencil_value];
  [renc setViewport:MTLViewport{.originX = 0.0,
                                .originY = 0.0,
                                .width = static_cast<double>(tex_w),
                                .height = static_cast<double>(tex_h),
                                .znear = 0.0,
                                .zfar = 1.0}];
  [renc setScissorRect:MTLScissorRect{.x = rect_x, .y = rect_y, .width = eff_w, .height = eff_h}];
  [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
  }
  [renc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }
  return true;
}

bool EdramManager::Impl::MaterializeTierASurfacesToRov(const EdramPassDesc& incoming_desc,
                                                       const EdramTierDecision& decision,
                                                       bool materialize_all) {
  if (rov_engine == nullptr || !rov_engine->IsInitialized() || context == nullptr ||
      !context->IsFrameActive() || live_tier_a_surfaces.empty()) {
    return false;
  }

  // Build tile masks for the incoming Tier-B pass so disjoint live Tier-A surfaces remain
  // untouched on Tier-A, fully cleared surfaces skip materialization, and contained surfaces
  // dispatch only the tight tile-row band intersecting [sync_tile_begin, sync_tile_end).
  EdramTileBitmask claimed_bits{};
  EdramTileBitmask cleared_bits{};
  EdramTileBitmask non_cleared_bits{};
  if (!materialize_all) {
    const auto mark_surf = [&](const EdramSurfaceDesc& sd) noexcept {
      if (!sd.active || sd.TileCount() == 0U) {
        return;
      }
      SetEdramTileBitmaskRange(claimed_bits, sd.edram_base, sd.TileCount());
      if (sd.cleared_before_load) {
        SetEdramTileBitmaskRange(cleared_bits, sd.edram_base, sd.TileCount());
      } else {
        SetEdramTileBitmaskRange(non_cleared_bits, sd.edram_base, sd.TileCount());
      }
    };
    for (const auto& ct : incoming_desc.color_targets) {
      mark_surf(ct);
    }
    mark_surf(incoming_desc.depth_target);
    for (std::size_t wi = 0U; wi < cleared_bits.size(); ++wi) {
      cleared_bits[wi] &= ~non_cleared_bits[wi];
    }
  }

  sync_scratch.clear();
  sync_row_ranges.clear();
  retained_tier_a_surfaces.clear();
  (void)decision;

  for (const auto& rec : live_tier_a_surfaces) {
    if (rec.texture == nil || rec.texture.storageMode == MTLStorageModeMemoryless ||
        rec.tile_count == 0U) {
      continue;
    }
    const std::uint32_t w =
        std::min<std::uint32_t>(rec.width, static_cast<std::uint32_t>(rec.texture.width));
    const std::uint32_t h =
        std::min<std::uint32_t>(rec.height, static_cast<std::uint32_t>(rec.texture.height));
    if (w == 0U || h == 0U) {
      continue;
    }
    if (materialize_all) {
      sync_scratch.push_back(rec);
      sync_row_ranges.push_back(SyncRowRange{.y_begin = 0U, .y_count = h});
      continue;
    }
    if (!SurfaceOverlapsTileSet(rec, claimed_bits)) {
      // Completely disjoint from the incoming Tier-B pass: keep resident on Tier-A!
      retained_tier_a_surfaces.push_back(rec);
      continue;
    }
    if (SurfaceContainedInTileSet(rec, cleared_bits)) {
      // 100% overwritten by cleared_before_load tiles in the incoming pass: drop without sync.
      continue;
    }
    // Materialize the full height [0, h) of any surviving overlapping surface before removing
    // `rec` from `live_tier_a_surfaces`, so no non-window rows are ever orphaned unmaterialized.
    sync_scratch.push_back(rec);
    sync_row_ranges.push_back(SyncRowRange{.y_begin = 0U, .y_count = h});
  }
  if (sync_scratch.empty()) {
    if (!materialize_all) {
      live_tier_a_surfaces.swap(retained_tier_a_surfaces);
      RebuildLiveTierATileMask();
    }
    return false;
  }

  if (!EnsureTierSyncPipelines()) {
    return false;
  }

  bool synced_any = false;
  @autoreleasepool {
    id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
    id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc == nil) {
      return false;
    }
    if (context->IsCaptureActive()) {
      comp_enc.label = @"Xello-EdramMaterializeTierAToTierB";
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kDispatch | GpuStage::kBlit,
                                      /*aliased_read=*/true);
    } else {
      [comp_enc
          barrierAfterQueueStages:MTLStageFragment
                     beforeStages:MTLStageDispatch | MTLStageBlit
                visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
    }

    id<MTL4ArgumentTable> comp_tbl = context->impl()->compute_argument_table;
    id<MTLTextureViewPool> pool = context->impl()->texture_view_pool;
    const std::uint64_t raw_edram_addr = rov_engine->raw_edram_buffer_gpu_address();

    bool depth_staging_used_in_enc = false;
    for (std::size_t si = 0U; si < sync_scratch.size(); ++si) {
      const auto& rec = sync_scratch[si];
      const SyncRowRange range = sync_row_ranges[si];
      const std::uint32_t w =
          std::min<std::uint32_t>(rec.width, static_cast<std::uint32_t>(rec.texture.width));
      const std::uint32_t row_h = range.y_count;
      if (w == 0U || row_h == 0U) {
        continue;
      }

      const bool is_64bpp = !rec.is_depth && IsColorRenderTargetFormat64Bpp(rec.color_format);
      const std::uint32_t pitch_px = (rec.pitch_pixels != 0U) ? rec.pitch_pixels : w;
      const std::uint32_t pitch_tiles =
          std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, rec.msaa_samples, is_64bpp));
      const bool is_msaa = (rec.texture.sampleCount > 1U);

      EdramTierSyncParams params{};
      params.edram_base = rec.edram_base & (edram_tile_count - 1U);
      params.edram_pitch_tiles = pitch_tiles;
      params.width = w;
      params.height = row_h;
      params.msaa_samples = static_cast<std::uint32_t>(rec.msaa_samples);
      params.format = rec.is_depth ? static_cast<std::uint32_t>(rec.depth_format)
                                   : static_cast<std::uint32_t>(rec.color_format);
      params.y_offset = range.y_begin;

      if (!rec.is_depth) {
        const ConstantRingSlice param_slice =
            context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
        const std::uint32_t view_slot = context->impl()->AllocateTransientViewSlot();
        if (!param_slice.valid() || view_slot == 0U) {
          continue;
        }
        std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
        const MTLResourceID tex_id = [pool setTextureView:rec.texture atIndex:view_slot];

        [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
        [comp_tbl setAddress:raw_edram_addr atIndex:1];
        [comp_tbl setTexture:tex_id atIndex:0];
        [comp_enc setArgumentTable:comp_tbl];
        [comp_enc setComputePipelineState:is_msaa ? sync_tier_a_color_msaa_to_rov_pso
                                                  : sync_tier_a_color_1x_to_rov_pso];
        [comp_enc dispatchThreads:MTLSizeMake(w, row_h, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        synced_any = true;
      } else if (!is_msaa) {
        const std::uint32_t buf_pitch = xello::base::AlignUp(w, k_depth_staging_pitch_align);
        const std::size_t staging_pixels =
            static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(row_h);
        if (!EnsureDepthStagingBuffers(staging_pixels)) {
          continue;
        }
        params.buffer_pitch_pixels = buf_pitch;
        const ConstantRingSlice param_slice =
            context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
        if (!param_slice.valid()) {
          continue;
        }
        std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

        // Guard against WAR on depth_staging_buf/stencil_staging_buf: queue-stage guard once for
        // prior encoders, and intra-encoder guard only before a 2nd+ 1x depth surface in this pass.
        if (!depth_staging_used_in_enc) {
          [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                               beforeStages:MTLStageBlit
                          visibilityOptions:MTL4VisibilityOptionNone];
        } else {
          [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionNone];
        }
        const MTLOrigin origin = MTLOriginMake(0, range.y_begin, 0);
        const MTLSize size = MTLSizeMake(w, row_h, 1);
        [comp_enc copyFromTexture:rec.texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:origin
                          sourceSize:size
                            toBuffer:depth_staging_buf
                   destinationOffset:0
              destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
            destinationBytesPerImage:0
                             options:MTLBlitOptionDepthFromDepthStencil];
        [comp_enc copyFromTexture:rec.texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:origin
                          sourceSize:size
                            toBuffer:stencil_staging_buf
                   destinationOffset:0
              destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch)
            destinationBytesPerImage:0
                             options:MTLBlitOptionStencilFromDepthStencil];

        if (barrier_tracker != nullptr) {
          barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
          (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                          GpuStage::kDispatch);
        } else {
          [comp_enc barrierAfterEncoderStages:MTLStageBlit
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        }

        [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
        [comp_tbl setAddress:depth_staging_buf.gpuAddress atIndex:1];
        [comp_tbl setAddress:stencil_staging_buf.gpuAddress atIndex:2];
        [comp_tbl setAddress:raw_edram_addr atIndex:3];
        [comp_enc setArgumentTable:comp_tbl];
        [comp_enc setComputePipelineState:sync_tier_a_depth_buf_to_rov_pso];
        [comp_enc dispatchThreads:MTLSizeMake(w, row_h, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        depth_staging_last_used_fence =
            std::max(depth_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
        depth_staging_used_in_enc = true;
        synced_any = true;
      } else {
        const ConstantRingSlice param_slice =
            context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
        const std::uint32_t d_slot = context->impl()->AllocateTransientViewSlot();
        const std::uint32_t s_slot = context->impl()->AllocateTransientViewSlot();
        if (!param_slice.valid() || d_slot == 0U || s_slot == 0U) {
          continue;
        }
        std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
        const MTLResourceID depth_id = [pool setTextureView:rec.texture atIndex:d_slot];
        const MTLResourceID stencil_id = (rec.stencil_view != nil)
                                             ? [pool setTextureView:rec.stencil_view atIndex:s_slot]
                                             : context->impl()->fallback_texture_view_id;

        [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
        [comp_tbl setAddress:raw_edram_addr atIndex:1];
        [comp_tbl setTexture:depth_id atIndex:0];
        [comp_tbl setTexture:stencil_id atIndex:1];
        [comp_enc setArgumentTable:comp_tbl];
        [comp_enc setComputePipelineState:sync_tier_a_depth_msaa_to_rov_pso];
        [comp_enc dispatchThreads:MTLSizeMake(w, row_h, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        synced_any = true;
      }
    }

    if (synced_any) {
      if (barrier_tracker != nullptr) {
        barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                     /*resource_aliased=*/true);
        const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
            ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
            GpuStage::kFragment | GpuStage::kDispatch, BarrierVisibility::kDeviceAndAlias);
        EmitBarrierOnEncoder(comp_enc, prod);
      } else {
        [comp_enc
            barrierAfterStages:MTLStageDispatch
             beforeQueueStages:MTLStageFragment | MTLStageDispatch
             visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
      }
      ++stats.tier_a_to_b_materializations;
      if (materialize_all) {
        live_tier_a_surfaces.clear();
        live_tier_a_tile_mask.fill(0ULL);
      } else {
        live_tier_a_surfaces.swap(retained_tier_a_surfaces);
        RebuildLiveTierATileMask();
      }
    }

    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
  }
  return synced_any;
}

bool EdramManager::Impl::UnpackRovToTierASurfaces(const EdramPassDesc& incoming_desc,
                                                  const EdramTierDecision& decision,
                                                  const std::array<bool, 4U>& unpack_color_mask,
                                                  bool unpack_depth,
                                                  const std::array<bool, 4U>& color_first_init,
                                                  bool depth_first_init, std::uint32_t width,
                                                  std::uint32_t height) {
  if (rov_engine == nullptr || !rov_engine->IsInitialized() || context == nullptr ||
      !context->IsFrameActive()) {
    return false;
  }

  bool any_1x_work = unpack_depth && active_depth_texture != nil &&
                     active_depth_texture.storageMode != MTLStorageModeMemoryless &&
                     active_depth_texture.sampleCount == 1U;
  bool any_msaa_work = unpack_depth && active_depth_texture != nil &&
                       active_depth_texture.storageMode != MTLStorageModeMemoryless &&
                       active_depth_texture.sampleCount > 1U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if (unpack_color_mask[i] && active_color_textures[i] != nil &&
        active_color_textures[i].storageMode != MTLStorageModeMemoryless) {
      if (active_color_textures[i].sampleCount == 1U) {
        any_1x_work = true;
      } else {
        any_msaa_work = true;
      }
    }
  }
  if ((!any_1x_work && !any_msaa_work) || !EnsureTierSyncPipelines()) {
    return false;
  }

  const auto compute_unpack_rows = [&](const EdramSurfaceDesc& sd, std::uint32_t pitch_tiles,
                                       std::uint32_t h, bool first_init,
                                       id<MTLTexture> dst_tex) noexcept -> SyncRowRange {
    if (first_init || dst_tex == nil || h == 0U || pitch_tiles == 0U) {
      return SyncRowRange{.y_begin = 0U, .y_count = h};
    }
    const void* const dst_ptr = (__bridge const void*)dst_tex;
    const std::uint32_t n = std::min(sd.TileCount(), edram_tile_count);
    const std::uint32_t surf_base = sd.edram_base & (edram_tile_count - 1U);
    if ((surf_base + n) > edram_tile_count) {
      return SyncRowRange{.y_begin = 0U, .y_count = h};
    }
    std::uint32_t min_dirty = edram_tile_count;
    std::uint32_t max_dirty = 0U;
    bool any_dirty = false;
    for (std::uint32_t i = 0U; i < n; ++i) {
      const std::uint32_t tile = surf_base + i;
      if (tile_tier_a_owner[tile] != dst_ptr) {
        min_dirty = std::min(min_dirty, tile);
        max_dirty = std::max(max_dirty, tile);
        any_dirty = true;
      }
    }
    if (!any_dirty) {
      if (decision.sync_tile_begin < decision.sync_tile_end) {
        return ComputeSyncRowRange(sd.edram_base, pitch_tiles, h, sd.msaa_samples,
                                   decision.sync_tile_begin, decision.sync_tile_end);
      }
      return SyncRowRange{.y_begin = 0U, .y_count = h};
    }
    if (decision.sync_tile_begin < decision.sync_tile_end) {
      const std::uint32_t surf_end = surf_base + n;
      const std::uint32_t ov_begin = std::max(surf_base, decision.sync_tile_begin);
      const std::uint32_t ov_end = std::min(surf_end, decision.sync_tile_end);
      if (ov_begin < ov_end) {
        min_dirty = std::min(min_dirty, ov_begin);
        max_dirty = std::max(max_dirty, ov_end - 1U);
      }
    }
    return ComputeSyncRowRange(sd.edram_base, pitch_tiles, h, sd.msaa_samples, min_dirty,
                               max_dirty + 1U);
  };

  bool unpacked_any = false;
  @autoreleasepool {
    id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
    const std::uint64_t raw_edram_addr = rov_engine->raw_edram_buffer_gpu_address();

    if (any_msaa_work) {
      id<MTL4ArgumentTable> fs_tbl = context->impl()->fragment_argument_table;
      bool rt0_and_depth_fused = false;

      // Fast path: fuse RT0 + Depth MSAA unpack into a single MTL4RenderCommandEncoder when both
      // target matching MSAA dimensions and row bounds (halves encoder/barrier overhead!).
      if (unpack_color_mask[0] && unpack_depth && active_color_textures[0] != nil &&
          active_depth_texture != nil &&
          active_color_textures[0].storageMode != MTLStorageModeMemoryless &&
          active_depth_texture.storageMode != MTLStorageModeMemoryless &&
          active_color_textures[0].sampleCount > 1U &&
          active_color_textures[0].sampleCount == active_depth_texture.sampleCount &&
          active_color_textures[0].width == active_depth_texture.width &&
          active_color_textures[0].height == active_depth_texture.height &&
          sync_msaa_depth_write_dss != nil) {
        id<MTLTexture> dst_ctex = active_color_textures[0];
        id<MTLTexture> dst_dtex = active_depth_texture;
        const auto sc = static_cast<std::uint8_t>(dst_ctex.sampleCount);
        const EdramSurfaceDesc& sd = incoming_desc.color_targets[0];
        const EdramSurfaceDesc& dd = incoming_desc.depth_target;
        const std::uint32_t cw = std::min<std::uint32_t>(
            (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width,
            static_cast<std::uint32_t>(dst_ctex.width));
        const std::uint32_t ch = std::min<std::uint32_t>(
            (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height,
            static_cast<std::uint32_t>(dst_ctex.height));
        const std::uint32_t dw = std::min<std::uint32_t>(
            (dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width,
            static_cast<std::uint32_t>(dst_dtex.width));
        const std::uint32_t dh = std::min<std::uint32_t>(
            (dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height,
            static_cast<std::uint32_t>(dst_dtex.height));
        const bool c_64bpp = IsColorRenderTargetFormat64Bpp(sd.color_format);
        const std::uint32_t c_pitch_tiles = std::max<std::uint32_t>(
            1U, EdramSurfacePitchTiles((sd.pitch_pixels != 0U) ? sd.pitch_pixels : cw,
                                       sd.msaa_samples, c_64bpp));
        const std::uint32_t d_pitch_tiles = std::max<std::uint32_t>(
            1U, EdramSurfacePitchTiles((dd.pitch_pixels != 0U) ? dd.pitch_pixels : dw,
                                       dd.msaa_samples, false));
        const SyncRowRange c_rows =
            compute_unpack_rows(sd, c_pitch_tiles, ch, color_first_init[0], dst_ctex);
        const SyncRowRange d_rows =
            compute_unpack_rows(dd, d_pitch_tiles, dh, depth_first_init, dst_dtex);
        if (cw > 0U && cw == dw && c_rows.y_count > 0U && c_rows.y_begin == d_rows.y_begin &&
            c_rows.y_count == d_rows.y_count) {
          id<MTLRenderPipelineState> pso =
              GetOrCreateMsaaColorDepthUnpackPso(sc, active_color_pixel_formats[0]);
          MTL4RenderPassDescriptor* mrp = msaa_unpack_rp_descs[(sc >= 4U) ? 1U : 0U];
          if (pso != nil && mrp != nil) {
            EdramTierSyncCombinedMsaaParams cparams{};
            cparams.color.edram_base = sd.edram_base & (edram_tile_count - 1U);
            cparams.color.edram_pitch_tiles = c_pitch_tiles;
            cparams.color.width = cw;
            cparams.color.height = c_rows.y_count;
            cparams.color.msaa_samples = static_cast<std::uint32_t>(sd.msaa_samples);
            cparams.color.format = static_cast<std::uint32_t>(sd.color_format);
            cparams.color.y_offset = c_rows.y_begin;

            cparams.depth.edram_base = dd.edram_base & (edram_tile_count - 1U);
            cparams.depth.edram_pitch_tiles = d_pitch_tiles;
            cparams.depth.width = dw;
            cparams.depth.height = d_rows.y_count;
            cparams.depth.msaa_samples = static_cast<std::uint32_t>(dd.msaa_samples);
            cparams.depth.format = static_cast<std::uint32_t>(dd.depth_format);
            cparams.depth.y_offset = d_rows.y_begin;

            const ConstantRingSlice param_slice =
                context->AllocateConstants(sizeof(EdramTierSyncCombinedMsaaParams), 16U);
            if (param_slice.valid()) {
              std::memcpy(param_slice.cpu_ptr, &cparams, sizeof(cparams));
              const bool full_cover = (cw == dst_ctex.width && c_rows.y_begin == 0U &&
                                       c_rows.y_count == dst_ctex.height);
              const MTLLoadAction c_load =
                  full_cover ? MTLLoadActionDontCare
                             : (color_first_init[0] ? MTLLoadActionClear : MTLLoadActionLoad);
              const MTLLoadAction d_load =
                  full_cover ? MTLLoadActionDontCare
                             : (depth_first_init ? MTLLoadActionClear : MTLLoadActionLoad);
              mrp.colorAttachments[0].texture = dst_ctex;
              mrp.colorAttachments[0].loadAction = c_load;
              mrp.colorAttachments[0].storeAction = MTLStoreActionStore;
              mrp.depthAttachment.texture = dst_dtex;
              mrp.depthAttachment.clearDepth = 1.0;
              mrp.depthAttachment.loadAction = d_load;
              mrp.depthAttachment.storeAction = MTLStoreActionStore;
              mrp.stencilAttachment.texture = dst_dtex;
              mrp.stencilAttachment.clearStencil = 0U;
              mrp.stencilAttachment.loadAction = d_load;
              mrp.stencilAttachment.storeAction = MTLStoreActionStore;
              mrp.renderTargetWidth = dst_ctex.width;
              mrp.renderTargetHeight = dst_ctex.height;
              mrp.defaultRasterSampleCount = sc;

              id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:mrp];
              mrp.colorAttachments[0].texture = nil;
              mrp.depthAttachment.texture = nil;
              mrp.stencilAttachment.texture = nil;
              if (renc != nil) {
                if (context->IsCaptureActive()) {
                  renc.label = @"Xello-EdramUnpackTierBToTierAMsaaColorDepth";
                }
                if (barrier_tracker != nullptr) {
                  barrier_tracker->BeginEncoder(EncoderDomain::kRender);
                  (void)EmitReadBarriersOnEncoder(renc, barrier_tracker,
                                                  ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                                  /*aliased_read=*/true);
                } else {
                  [renc barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                                   beforeStages:MTLStageFragment
                              visibilityOptions:MTL4VisibilityOptionDevice |
                                                MTL4VisibilityOptionResourceAlias];
                }
                [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
                [fs_tbl setAddress:raw_edram_addr atIndex:1];
                [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
                [renc setRenderPipelineState:pso];
                [renc setDepthStencilState:sync_msaa_depth_write_dss];
                [renc setViewport:MTLViewport{.originX = 0.0,
                                              .originY = static_cast<double>(c_rows.y_begin),
                                              .width = static_cast<double>(cw),
                                              .height = static_cast<double>(c_rows.y_count),
                                              .znear = 0.0,
                                              .zfar = 1.0}];
                [renc setScissorRect:MTLScissorRect{
                                         .x = 0U,
                                         .y = c_rows.y_begin,
                                         .width = cw,
                                         .height = c_rows.y_count,
                                     }];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (barrier_tracker != nullptr) {
                  barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                               /*resource_aliased=*/true);
                  const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
                      ResourceDomain::kRenderTarget, GpuStage::kFragment, GpuStage::kFragment,
                      BarrierVisibility::kDeviceAndAlias);
                  EmitBarrierOnEncoder(renc, prod);
                }
                [renc endEncoding];
                if (barrier_tracker != nullptr) {
                  barrier_tracker->EndEncoder();
                }
                rt0_and_depth_fused = true;
                unpacked_any = true;
              }
            }
          }
        }
      }

      for (std::uint32_t i = rt0_and_depth_fused ? 1U : 0U; i < 4U; ++i) {
        id<MTLTexture> dst_tex = active_color_textures[i];
        if (!unpack_color_mask[i] || dst_tex == nil ||
            dst_tex.storageMode == MTLStorageModeMemoryless || dst_tex.sampleCount <= 1U) {
          continue;
        }
        const auto sc = static_cast<std::uint8_t>(dst_tex.sampleCount);
        const EdramSurfaceDesc& sd = incoming_desc.color_targets[i];
        const std::uint32_t sd_w =
            (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width;
        const std::uint32_t sd_h =
            (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height;
        const std::uint32_t w =
            std::min<std::uint32_t>(sd_w, static_cast<std::uint32_t>(dst_tex.width));
        const std::uint32_t h =
            std::min<std::uint32_t>(sd_h, static_cast<std::uint32_t>(dst_tex.height));
        if (w == 0U || h == 0U) {
          continue;
        }
        const bool is_64bpp = IsColorRenderTargetFormat64Bpp(sd.color_format);
        const std::uint32_t pitch_px = (sd.pitch_pixels != 0U) ? sd.pitch_pixels : w;
        const std::uint32_t pitch_tiles = std::max<std::uint32_t>(
            1U, EdramSurfacePitchTiles(pitch_px, sd.msaa_samples, is_64bpp));
        const SyncRowRange rows =
            compute_unpack_rows(sd, pitch_tiles, h, color_first_init[i], dst_tex);
        if (rows.y_count == 0U) {
          continue;
        }
        id<MTLRenderPipelineState> pso =
            GetOrCreateMsaaColorUnpackPso(sc, active_color_pixel_formats[i]);
        MTL4RenderPassDescriptor* mrp = msaa_unpack_rp_descs[(sc >= 4U) ? 1U : 0U];
        if (pso == nil || mrp == nil) {
          continue;
        }
        EdramTierSyncParams params{};
        params.edram_base = sd.edram_base & (edram_tile_count - 1U);
        params.edram_pitch_tiles = pitch_tiles;
        params.width = w;
        params.height = rows.y_count;
        params.msaa_samples = static_cast<std::uint32_t>(sd.msaa_samples);
        params.format = static_cast<std::uint32_t>(sd.color_format);
        params.y_offset = rows.y_begin;
        const ConstantRingSlice param_slice =
            context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
        if (!param_slice.valid()) {
          continue;
        }
        std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

        const bool full_cover =
            (w == dst_tex.width && rows.y_begin == 0U && rows.y_count == dst_tex.height);
        mrp.colorAttachments[0].texture = dst_tex;
        mrp.colorAttachments[0].loadAction =
            full_cover ? MTLLoadActionDontCare
                       : (color_first_init[i] ? MTLLoadActionClear : MTLLoadActionLoad);
        mrp.colorAttachments[0].storeAction = MTLStoreActionStore;
        mrp.depthAttachment.texture = nil;
        mrp.depthAttachment.loadAction = MTLLoadActionDontCare;
        mrp.depthAttachment.storeAction = MTLStoreActionDontCare;
        mrp.stencilAttachment.texture = nil;
        mrp.stencilAttachment.loadAction = MTLLoadActionDontCare;
        mrp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        mrp.renderTargetWidth = dst_tex.width;
        mrp.renderTargetHeight = dst_tex.height;
        mrp.defaultRasterSampleCount = sc;

        id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:mrp];
        mrp.colorAttachments[0].texture = nil;
        if (renc == nil) {
          continue;
        }
        if (context->IsCaptureActive()) {
          renc.label = @"Xello-EdramUnpackTierBToTierAMsaaColor";
        }
        if (barrier_tracker != nullptr) {
          barrier_tracker->BeginEncoder(EncoderDomain::kRender);
          (void)EmitReadBarriersOnEncoder(renc, barrier_tracker, ResourceDomain::kEdramBuffer,
                                          GpuStage::kFragment, /*aliased_read=*/true);
        } else {
          [renc barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                           beforeStages:MTLStageFragment
                      visibilityOptions:MTL4VisibilityOptionDevice |
                                        MTL4VisibilityOptionResourceAlias];
        }
        [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
        [fs_tbl setAddress:raw_edram_addr atIndex:1];
        [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
        [renc setRenderPipelineState:pso];
        [renc setViewport:MTLViewport{.originX = 0.0,
                                      .originY = static_cast<double>(rows.y_begin),
                                      .width = static_cast<double>(w),
                                      .height = static_cast<double>(rows.y_count),
                                      .znear = 0.0,
                                      .zfar = 1.0}];
        [renc setScissorRect:MTLScissorRect{
                                 .x = 0U, .y = rows.y_begin, .width = w, .height = rows.y_count}];
        [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (barrier_tracker != nullptr) {
          barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                       /*resource_aliased=*/true);
          const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
              ResourceDomain::kRenderTarget, GpuStage::kFragment, GpuStage::kFragment,
              BarrierVisibility::kDeviceAndAlias);
          EmitBarrierOnEncoder(renc, prod);
        }
        [renc endEncoding];
        if (barrier_tracker != nullptr) {
          barrier_tracker->EndEncoder();
        }
        unpacked_any = true;
      }

      if (!rt0_and_depth_fused && unpack_depth && active_depth_texture != nil &&
          active_depth_texture.storageMode != MTLStorageModeMemoryless &&
          active_depth_texture.sampleCount > 1U && sync_msaa_depth_write_dss != nil) {
        id<MTLTexture> dst_dtex = active_depth_texture;
        const auto sc = static_cast<std::uint8_t>(dst_dtex.sampleCount);
        const EdramSurfaceDesc& dd = incoming_desc.depth_target;
        const std::uint32_t dd_w =
            (dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width;
        const std::uint32_t dd_h =
            (dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height;
        const std::uint32_t w =
            std::min<std::uint32_t>(dd_w, static_cast<std::uint32_t>(dst_dtex.width));
        const std::uint32_t h =
            std::min<std::uint32_t>(dd_h, static_cast<std::uint32_t>(dst_dtex.height));
        const std::uint32_t pitch_px = (dd.pitch_pixels != 0U) ? dd.pitch_pixels : w;
        const std::uint32_t pitch_tiles =
            std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, dd.msaa_samples, false));
        const SyncRowRange rows =
            compute_unpack_rows(dd, pitch_tiles, h, depth_first_init, dst_dtex);
        id<MTLRenderPipelineState> pso = GetOrCreateMsaaDepthUnpackPso(sc);
        MTL4RenderPassDescriptor* mrp = msaa_unpack_rp_descs[(sc >= 4U) ? 1U : 0U];
        if (w > 0U && rows.y_count > 0U && pso != nil && mrp != nil) {
          EdramTierSyncParams params{};
          params.edram_base = dd.edram_base & (edram_tile_count - 1U);
          params.edram_pitch_tiles = pitch_tiles;
          params.width = w;
          params.height = rows.y_count;
          params.msaa_samples = static_cast<std::uint32_t>(dd.msaa_samples);
          params.format = static_cast<std::uint32_t>(dd.depth_format);
          params.y_offset = rows.y_begin;
          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
          if (param_slice.valid()) {
            std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
            const bool full_cover =
                (w == dst_dtex.width && rows.y_begin == 0U && rows.y_count == dst_dtex.height);
            const MTLLoadAction ds_load =
                full_cover ? MTLLoadActionDontCare
                           : (depth_first_init ? MTLLoadActionClear : MTLLoadActionLoad);
            mrp.colorAttachments[0].texture = nil;
            mrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            mrp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
            mrp.depthAttachment.texture = dst_dtex;
            mrp.depthAttachment.clearDepth = 1.0;
            mrp.depthAttachment.loadAction = ds_load;
            mrp.depthAttachment.storeAction = MTLStoreActionStore;
            mrp.stencilAttachment.texture = dst_dtex;
            mrp.stencilAttachment.clearStencil = 0U;
            mrp.stencilAttachment.loadAction = ds_load;
            mrp.stencilAttachment.storeAction = MTLStoreActionStore;
            mrp.renderTargetWidth = dst_dtex.width;
            mrp.renderTargetHeight = dst_dtex.height;
            mrp.defaultRasterSampleCount = sc;

            id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:mrp];
            mrp.depthAttachment.texture = nil;
            mrp.stencilAttachment.texture = nil;
            if (renc != nil) {
              if (context->IsCaptureActive()) {
                renc.label = @"Xello-EdramUnpackTierBToTierAMsaaDepth";
              }
              if (barrier_tracker != nullptr) {
                barrier_tracker->BeginEncoder(EncoderDomain::kRender);
                (void)EmitReadBarriersOnEncoder(renc, barrier_tracker, ResourceDomain::kEdramBuffer,
                                                GpuStage::kFragment, /*aliased_read=*/true);
              } else {
                [renc barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                                 beforeStages:MTLStageFragment
                            visibilityOptions:MTL4VisibilityOptionDevice |
                                              MTL4VisibilityOptionResourceAlias];
              }
              [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
              [fs_tbl setAddress:raw_edram_addr atIndex:1];
              [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
              [renc setRenderPipelineState:pso];
              [renc setDepthStencilState:sync_msaa_depth_write_dss];
              [renc setViewport:MTLViewport{.originX = 0.0,
                                            .originY = static_cast<double>(rows.y_begin),
                                            .width = static_cast<double>(w),
                                            .height = static_cast<double>(rows.y_count),
                                            .znear = 0.0,
                                            .zfar = 1.0}];
              [renc setScissorRect:MTLScissorRect{.x = 0U,
                                                  .y = rows.y_begin,
                                                  .width = w,
                                                  .height = rows.y_count}];
              [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
              if (barrier_tracker != nullptr) {
                barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                             /*resource_aliased=*/true);
                const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
                    ResourceDomain::kRenderTarget, GpuStage::kFragment, GpuStage::kFragment,
                    BarrierVisibility::kDeviceAndAlias);
                EmitBarrierOnEncoder(renc, prod);
              }
              [renc endEncoding];
              if (barrier_tracker != nullptr) {
                barrier_tracker->EndEncoder();
              }
              unpacked_any = true;
            }
          }
        }
      }

      if (!any_1x_work) {
        if (unpacked_any) {
          ++stats.tier_b_to_a_unpacks;
        }
        return unpacked_any;
      }
    }

    id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc == nil) {
      if (unpacked_any) {
        ++stats.tier_b_to_a_unpacks;
      }
      return unpacked_any;
    }
    if (context->IsCaptureActive()) {
      comp_enc.label = @"Xello-EdramUnpackTierBToTierA";
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kEdramBuffer,
                                      GpuStage::kDispatch, /*aliased_read=*/true);
    } else {
      [comp_enc
          barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                     beforeStages:MTLStageDispatch
                visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
    }

    id<MTL4ArgumentTable> comp_tbl = context->impl()->compute_argument_table;

    // Guard against WAR on color_staging_buf / depth_staging_buf from any preceding encoder.
    [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                         beforeStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionNone];

    bool color_staging_used_in_enc = false;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if (!unpack_color_mask[i] || active_color_textures[i] == nil ||
          active_color_textures[i].storageMode == MTLStorageModeMemoryless ||
          active_color_textures[i].sampleCount != 1U) {
        continue;
      }
      const EdramSurfaceDesc& sd = incoming_desc.color_targets[i];
      const std::uint32_t sd_w = (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width;
      const std::uint32_t sd_h =
          (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height;
      const std::uint32_t w =
          std::min<std::uint32_t>(sd_w, static_cast<std::uint32_t>(active_color_textures[i].width));
      const std::uint32_t h = std::min<std::uint32_t>(
          sd_h, static_cast<std::uint32_t>(active_color_textures[i].height));
      if (w == 0U || h == 0U) {
        continue;
      }
      const bool is_64bpp = IsColorRenderTargetFormat64Bpp(sd.color_format);
      const std::uint32_t pitch_px = (sd.pitch_pixels != 0U) ? sd.pitch_pixels : w;
      const std::uint32_t pitch_tiles =
          std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, sd.msaa_samples, is_64bpp));
      const SyncRowRange rows =
          compute_unpack_rows(sd, pitch_tiles, h, color_first_init[i], active_color_textures[i]);
      if (rows.y_count == 0U) {
        continue;
      }

      std::uint32_t bpp = 4U;
      const std::uint32_t fmt_kind = MtlColorFormatKind(active_color_pixel_formats[i], &bpp);
      const std::uint32_t row_bytes = xello::base::AlignUp(w * bpp, k_color_staging_row_align);
      const std::uint32_t buf_pitch_px = row_bytes / bpp;
      if (!EnsureColorStagingBuffer(static_cast<std::size_t>(row_bytes) *
                                    static_cast<std::size_t>(rows.y_count))) {
        continue;
      }

      EdramTierSyncParams params{};
      params.edram_base = sd.edram_base & (edram_tile_count - 1U);
      params.edram_pitch_tiles = pitch_tiles;
      params.width = w;
      params.height = rows.y_count;
      params.msaa_samples = static_cast<std::uint32_t>(sd.msaa_samples);
      params.format = static_cast<std::uint32_t>(sd.color_format);
      params.mtl_pixel_format_kind = fmt_kind;
      params.buffer_pitch_pixels = buf_pitch_px;
      params.y_offset = rows.y_begin;

      const ConstantRingSlice param_slice =
          context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
      if (!param_slice.valid()) {
        continue;
      }
      std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

      if (color_staging_used_in_enc) {
        // Guard against WAR on color_staging_buf before a subsequent MRT overwrites it.
        [comp_enc barrierAfterEncoderStages:MTLStageBlit
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionNone];
      }

      [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
      [comp_tbl setAddress:raw_edram_addr atIndex:1];
      [comp_tbl setAddress:color_staging_buf.gpuAddress atIndex:2];
      [comp_enc setArgumentTable:comp_tbl];
      [comp_enc setComputePipelineState:sync_rov_to_tier_a_color_buf_pso];
      [comp_enc dispatchThreads:MTLSizeMake(w, rows.y_count, 1)
          threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

      if (barrier_tracker != nullptr) {
        barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
        (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                        GpuStage::kBlit);
      } else {
        [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageBlit
                          visibilityOptions:MTL4VisibilityOptionDevice];
      }

      [comp_enc copyFromBuffer:color_staging_buf
                  sourceOffset:0
             sourceBytesPerRow:static_cast<NSUInteger>(row_bytes)
           sourceBytesPerImage:0
                    sourceSize:MTLSizeMake(w, rows.y_count, 1)
                     toTexture:active_color_textures[i]
              destinationSlice:0
              destinationLevel:0
             destinationOrigin:MTLOriginMake(0, rows.y_begin, 0)];
      color_staging_last_used_fence =
          std::max(color_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
      color_staging_used_in_enc = true;
      unpacked_any = true;
    }

    if (unpack_depth && active_depth_texture != nil &&
        active_depth_texture.storageMode != MTLStorageModeMemoryless &&
        active_depth_texture.sampleCount == 1U) {
      const EdramSurfaceDesc& dd = incoming_desc.depth_target;
      const std::uint32_t dd_w = (dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width;
      const std::uint32_t dd_h =
          (dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height;
      const std::uint32_t w =
          std::min<std::uint32_t>(dd_w, static_cast<std::uint32_t>(active_depth_texture.width));
      const std::uint32_t h =
          std::min<std::uint32_t>(dd_h, static_cast<std::uint32_t>(active_depth_texture.height));
      const std::uint32_t pitch_px = (dd.pitch_pixels != 0U) ? dd.pitch_pixels : w;
      const std::uint32_t pitch_tiles =
          std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, dd.msaa_samples, false));
      const SyncRowRange rows =
          compute_unpack_rows(dd, pitch_tiles, h, depth_first_init, active_depth_texture);
      if (w > 0U && rows.y_count > 0U) {
        const std::uint32_t buf_pitch = xello::base::AlignUp(w, k_depth_staging_pitch_align);
        const std::size_t staging_pixels =
            static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(rows.y_count);
        if (EnsureDepthStagingBuffers(staging_pixels)) {
          EdramTierSyncParams params{};
          params.edram_base = dd.edram_base & (edram_tile_count - 1U);
          params.edram_pitch_tiles = pitch_tiles;
          params.width = w;
          params.height = rows.y_count;
          params.msaa_samples = static_cast<std::uint32_t>(dd.msaa_samples);
          params.format = static_cast<std::uint32_t>(dd.depth_format);
          params.buffer_pitch_pixels = buf_pitch;
          params.y_offset = rows.y_begin;

          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
          if (param_slice.valid()) {
            std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
            [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
            [comp_tbl setAddress:raw_edram_addr atIndex:1];
            [comp_tbl setAddress:depth_staging_buf.gpuAddress atIndex:2];
            [comp_tbl setAddress:stencil_staging_buf.gpuAddress atIndex:3];
            [comp_enc setArgumentTable:comp_tbl];
            [comp_enc setComputePipelineState:sync_rov_to_tier_a_depth_buf_pso];
            [comp_enc dispatchThreads:MTLSizeMake(w, rows.y_count, 1)
                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

            if (barrier_tracker != nullptr) {
              barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
              (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker,
                                              ResourceDomain::kStagingBuffer, GpuStage::kBlit);
            } else {
              [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                              beforeEncoderStages:MTLStageBlit
                                visibilityOptions:MTL4VisibilityOptionDevice];
            }

            const MTLSize copy_size = MTLSizeMake(w, rows.y_count, 1);
            const MTLOrigin dst_origin = MTLOriginMake(0, rows.y_begin, 0);
            [comp_enc copyFromBuffer:depth_staging_buf
                        sourceOffset:0
                   sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
                 sourceBytesPerImage:0
                          sourceSize:copy_size
                           toTexture:active_depth_texture
                    destinationSlice:0
                    destinationLevel:0
                   destinationOrigin:dst_origin
                             options:MTLBlitOptionDepthFromDepthStencil];
            [comp_enc copyFromBuffer:stencil_staging_buf
                        sourceOffset:0
                   sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch)
                 sourceBytesPerImage:0
                          sourceSize:copy_size
                           toTexture:active_depth_texture
                    destinationSlice:0
                    destinationLevel:0
                   destinationOrigin:dst_origin
                             options:MTLBlitOptionStencilFromDepthStencil];
            depth_staging_last_used_fence =
                std::max(depth_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
            unpacked_any = true;
          }
        }
      }
    }

    if (unpacked_any) {
      if (barrier_tracker != nullptr) {
        barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit,
                                     /*resource_aliased=*/true);
        const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
            ResourceDomain::kRenderTarget, GpuStage::kBlit, GpuStage::kFragment,
            BarrierVisibility::kDeviceAndAlias);
        EmitBarrierOnEncoder(comp_enc, prod);
      } else {
        [comp_enc
            barrierAfterStages:MTLStageBlit
             beforeQueueStages:MTLStageFragment
             visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
      }
      ++stats.tier_b_to_a_unpacks;
    }

    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
  }
  return unpacked_any;
}

bool EdramManager::ResolveDepthToGuestRam(const EdramDepthTransferRequest& request,
                                          Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  const std::uint8_t sample_count = MsaaSampleCount(request.msaa_samples);
  id<MTLTexture> depth_tex = impl_->active_depth_texture;
  id<MTLTexture> stencil_view = impl_->active_depth_stencil_view;

  // If the active depth texture is memoryless or nil, look up the matching persistent private
  // depth surface for this edram_base so compute/blit can read it safely.
  if (depth_tex == nil || depth_tex.storageMode == MTLStorageModeMemoryless) {
    const std::uint32_t req_w =
        std::max(request.rect_x + request.rect_width, impl_->active_pass.width);
    const std::uint32_t req_h =
        std::max(request.rect_y + request.rect_height, impl_->active_pass.height);
    CachedEdramSurface* surf = impl_->GetOrCreateSurface(
        request.edram_base, req_w, req_h, sample_count, MTLPixelFormatDepth32Float_Stencil8,
        /*is_depth=*/true, /*memoryless=*/false);
    if (surf == nullptr || surf->texture == nil) {
      return false;
    }
    depth_tex = surf->texture;
    stencil_view = surf->stencil_view;
  }

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
  }

  const std::uint32_t pitch_pixels =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;
  const std::uint32_t buf_pitch =
      xello::base::AlignUp(request.rect_width, k_depth_staging_pitch_align);

  shaders::EdramDepthResolveParams params{};
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = pitch_pixels;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.is_d24fs8 = (request.depth_format == DepthRenderTargetFormat::kD24FS8) ? 1U : 0U;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags = (request.guest_tiled ? shaders::k_edram_depth_flag_guest_tiled : 0U) |
                 (request.include_stencil ? shaders::k_edram_depth_flag_has_stencil : 0U);
  params.buffer_pitch_pixels = buf_pitch;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramDepthResolveParams), 16U);
  if (!param_slice.valid()) {
    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  const bool is_msaa = (depth_tex.sampleCount > 1U);

  if (!is_msaa) {
    // 1x path: unified MTL4ComputeCommandEncoder blit extraction using
    // MTLBlitOptionDepthFromDepthStencil / MTLBlitOptionStencilFromDepthStencil -> intra-pass
    // barrier -> edram_resolve_depth_buffer_compute straight into guestRAMBuffer!
    const std::size_t staging_pixels =
        static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(request.rect_height);
    if (!impl_->EnsureDepthStagingBuffers(staging_pixels)) {
      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
      return false;
    }

    if (barrier_tracker != nullptr) {
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kBlit);
    }

    // Prevent WAR hazard on depth_staging_buf / stencil_staging_buf across back-to-back depth
    // resolves or preceding Tier-A<->Tier-B sync / depth uploads in the same command buffer.
    [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionNone];

    const MTLOrigin origin = MTLOriginMake(request.rect_x, request.rect_y, 0);
    const MTLSize size = MTLSizeMake(request.rect_width, request.rect_height, 1);

    [comp_enc copyFromTexture:depth_tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:origin
                      sourceSize:size
                        toBuffer:impl_->depth_staging_buf
               destinationOffset:0
          destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
        destinationBytesPerImage:0
                         options:MTLBlitOptionDepthFromDepthStencil];

    if (request.include_stencil) {
      [comp_enc copyFromTexture:depth_tex
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:origin
                        sourceSize:size
                          toBuffer:impl_->stencil_staging_buf
                 destinationOffset:0
            destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch)
          destinationBytesPerImage:0
                           options:MTLBlitOptionStencilFromDepthStencil];
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                      GpuStage::kDispatch);
    } else {
      [comp_enc barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }

    [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
    [comp_tbl setAddress:impl_->depth_staging_buf.gpuAddress atIndex:1];
    [comp_tbl setAddress:impl_->stencil_staging_buf.gpuAddress atIndex:2];
    [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:3];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:impl_->depth_resolve_buf_pso];
    [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    impl_->depth_staging_last_used_fence = std::max(impl_->depth_staging_last_used_fence,
                                                    impl_->context->LastSubmittedFenceValue() + 1U);
  } else {
    // 2x / 4x MSAA depth path: read texture2d_ms<float> + X32_Stencil8 view via MTLTextureViewPool.
    if (barrier_tracker != nullptr) {
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kDispatch);
    }

    const std::uint32_t d_slot = impl_->context->impl()->AllocateTransientViewSlot();
    const std::uint32_t s_slot = impl_->context->impl()->AllocateTransientViewSlot();
    if (d_slot == 0U || s_slot == 0U) {
      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
      return false;
    }

    id<MTLTextureViewPool> pool = impl_->context->impl()->texture_view_pool;
    const MTLResourceID depth_id = [pool setTextureView:depth_tex atIndex:d_slot];
    const MTLResourceID stencil_id = (stencil_view != nil)
                                         ? [pool setTextureView:stencil_view atIndex:s_slot]
                                         : impl_->context->impl()->fallback_texture_view_id;

    [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
    [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
    [comp_tbl setTexture:depth_id atIndex:0];
    [comp_tbl setTexture:stencil_id atIndex:1];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:impl_->depth_resolve_msaa_pso];
    [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                 /*resource_aliased=*/true);
  }
  [comp_enc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }

  // Mark resolved guest RAM range dirty + GPU-written so TextureCache bypasses stale CPU CRC32.
  const std::uint32_t aligned_h =
      request.guest_tiled ? xello::base::AlignUp(request.guest_offset_y + request.rect_height, 32U)
                          : (request.guest_offset_y + request.rect_height);
  const std::uint32_t aligned_p =
      request.guest_tiled ? xello::base::AlignUp(pitch_pixels, 32U) : pitch_pixels;
  const std::uint32_t resolved_byte_len = aligned_p * aligned_h * 4U;
  if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    impl_->memory->dirty_tracker().MarkRangeDirty(params.guest_base_bytes, resolved_byte_len);
  }
  if (impl_->texture_cache != nullptr) {
    impl_->texture_cache->MarkGpuWrittenRange(params.guest_base_bytes, resolved_byte_len);
  }

  if (request.clear_after_resolve) {
    // Clear the GPU depth+stencil texture over the exact resolved rect (preserving surrounding
    // depth/stencil pixels on sub-rect resolves!).
    (void)impl_->ClearDepthTextureRect(
        depth_tex, request.rect_x, request.rect_y, request.rect_width, request.rect_height,
        request.clear_depth_value, request.clear_stencil_value, barrier_tracker);
    const EdramSurfaceDesc& dt = impl_->active_pass_desc.depth_target;
    const std::uint32_t raw_w =
        (dt.active && dt.pitch_pixels != 0U)
            ? dt.pitch_pixels
            : ((impl_->active_pass.width != 0U) ? impl_->active_pass.width
                                                : static_cast<std::uint32_t>(depth_tex.width));
    const std::uint32_t surf_w =
        std::min<std::uint32_t>(raw_w, static_cast<std::uint32_t>(depth_tex.width));
    const std::uint32_t raw_h =
        (dt.active && dt.height_pixels != 0U)
            ? dt.height_pixels
            : ((impl_->active_pass.height != 0U) ? impl_->active_pass.height
                                                 : static_cast<std::uint32_t>(depth_tex.height));
    const std::uint32_t surf_h =
        std::min<std::uint32_t>(raw_h, static_cast<std::uint32_t>(depth_tex.height));
    const std::uint32_t tile_w_px = (request.msaa_samples == MsaaSamples::k4X) ? 40U : 80U;
    const bool is_full_surface = (request.rect_x == 0U && request.rect_y == 0U &&
                                  xello::base::AlignUp(request.rect_width, tile_w_px) >= surf_w &&
                                  request.rect_height >= surf_h);
    if (is_full_surface && dt.active) {
      ClearSurface(dt);
    }
  }

  ++impl_->stats.depth_resolves_dispatched;
  return true;
}

bool EdramManager::ClearDepthRect(std::uint32_t edram_base, MsaaSamples msaa_samples,
                                  std::uint32_t rect_x, std::uint32_t rect_y,
                                  std::uint32_t rect_width, std::uint32_t rect_height,
                                  float clear_depth_value, std::uint8_t clear_stencil_value,
                                  Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      rect_width == 0U || rect_height == 0U) {
    return false;
  }
  const std::uint8_t sample_count = MsaaSampleCount(msaa_samples);
  const std::uint32_t masked_base = edram_base & (edram_tile_count - 1U);
  id<MTLTexture> depth_tex = nil;
  if (impl_->active_depth_texture != nil &&
      impl_->active_depth_texture.storageMode != MTLStorageModeMemoryless &&
      impl_->active_depth_texture.sampleCount == sample_count &&
      impl_->active_pass_desc.depth_target.active &&
      (impl_->active_pass_desc.depth_target.edram_base & (edram_tile_count - 1U)) == masked_base) {
    depth_tex = impl_->active_depth_texture;
  } else {
    std::uint64_t best_seq = 0U;
    for (const auto& [key, surf] : impl_->surface_cache) {
      if (key.is_depth && !key.memoryless && key.sample_count == sample_count &&
          (key.edram_base & (edram_tile_count - 1U)) == masked_base && surf.texture != nil &&
          surf.last_used_seq >= best_seq) {
        best_seq = surf.last_used_seq;
        depth_tex = surf.texture;
      }
    }
  }
  if (depth_tex == nil) {
    return false;
  }
  return impl_->ClearDepthTextureRect(depth_tex, rect_x, rect_y, rect_width, rect_height,
                                      clear_depth_value, clear_stencil_value, barrier_tracker);
}

bool EdramManager::UploadDepthFromGuestRam(const EdramDepthTransferRequest& request,
                                           std::uint32_t target_width, std::uint32_t target_height,
                                           Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  const std::uint32_t dst_w = std::max(target_width, request.rect_x + request.rect_width);
  const std::uint32_t dst_h = std::max(target_height, request.rect_y + request.rect_height);
  CachedEdramSurface* surf = impl_->GetOrCreateSurface(
      request.edram_base, dst_w, dst_h, /*sample_count=*/1U, MTLPixelFormatDepth32Float_Stencil8,
      /*is_depth=*/true, /*memoryless=*/false);
  if (surf == nullptr || surf->texture == nil) {
    return false;
  }
  surf->initialized = true;

  const std::uint32_t buf_pitch =
      xello::base::AlignUp(request.rect_width, k_depth_staging_pitch_align);
  const std::size_t staging_pixels =
      static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(request.rect_height);
  if (!impl_->EnsureDepthStagingBuffers(staging_pixels)) {
    return false;
  }

  const std::uint32_t guest_pitch =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;

  shaders::EdramDepthResolveParams params{};
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = guest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.is_d24fs8 = (request.depth_format == DepthRenderTargetFormat::kD24FS8) ? 1U : 0U;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags = (request.guest_tiled ? shaders::k_edram_depth_flag_guest_tiled : 0U) |
                 (request.include_stencil ? shaders::k_edram_depth_flag_has_stencil : 0U);
  params.buffer_pitch_pixels = buf_pitch;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramDepthResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    std::array<BarrierRecord, 2U> ram_barriers{};
    const std::size_t ram_count = barrier_tracker->PlanReadBarriers(
        ResourceDomain::kGuestRam, GpuStage::kDispatch, /*aliased_read=*/false, ram_barriers);
    for (std::size_t bi = 0U; bi < ram_count; ++bi) {
      EmitBarrierOnEncoder(comp_enc, ram_barriers[bi]);
    }
  }

  // Prevent WAR on depth_staging_buf / stencil_staging_buf from any prior encoder.
  [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                       beforeStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionNone];

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
  [comp_tbl setAddress:impl_->depth_staging_buf.gpuAddress atIndex:2];
  [comp_tbl setAddress:impl_->stencil_staging_buf.gpuAddress atIndex:3];

  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->depth_upload_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
    (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                    GpuStage::kBlit);
  } else {
    [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageBlit
                      visibilityOptions:MTL4VisibilityOptionDevice];
  }

  const MTLOrigin dst_origin = MTLOriginMake(request.rect_x, request.rect_y, 0);
  const MTLSize copy_size = MTLSizeMake(request.rect_width, request.rect_height, 1);

  [comp_enc copyFromBuffer:impl_->depth_staging_buf
              sourceOffset:0
         sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
       sourceBytesPerImage:0
                sourceSize:copy_size
                 toTexture:surf->texture
          destinationSlice:0
          destinationLevel:0
         destinationOrigin:dst_origin
                   options:MTLBlitOptionDepthFromDepthStencil];

  if (request.include_stencil) {
    [comp_enc copyFromBuffer:impl_->stencil_staging_buf
                sourceOffset:0
           sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch)
         sourceBytesPerImage:0
                  sourceSize:copy_size
                   toTexture:surf->texture
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:dst_origin
                     options:MTLBlitOptionStencilFromDepthStencil];
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
  }
  impl_->depth_staging_last_used_fence = std::max(impl_->depth_staging_last_used_fence,
                                                  impl_->context->LastSubmittedFenceValue() + 1U);
  [comp_enc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }

  impl_->active_depth_texture = surf->texture;
  impl_->active_depth_stencil_view = surf->stencil_view;
  const EdramSurfaceDesc uploaded_desc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = false,
      .edram_base = request.edram_base & (edram_tile_count - 1U),
      .pitch_pixels = dst_w,
      .height_pixels = dst_h,
      .msaa_samples = MsaaSamples::k1X,
      .depth_format = request.depth_format,
  };
  impl_->RecordLiveTierASurface(LiveTierASurfaceRecord{
      .texture = surf->texture,
      .stencil_view = surf->stencil_view,
      .edram_base = uploaded_desc.edram_base,
      .tile_count = uploaded_desc.TileCount(),
      .width = dst_w,
      .height = dst_h,
      .pitch_pixels = dst_w,
      .msaa_samples = MsaaSamples::k1X,
      .is_depth = true,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
      .depth_format = request.depth_format,
  });
  ++impl_->stats.depth_uploads_dispatched;
  return true;
}

bool EdramManager::MaterializeLiveTierAToRovForResolve() {
  if (!impl_->initialized || impl_->rov_engine == nullptr || !impl_->rov_engine->IsInitialized()) {
    return false;
  }
  if (!impl_->MaterializeTierASurfacesToRov(EdramPassDesc{}, EdramTierDecision{},
                                            /*materialize_all=*/true)) {
    return false;
  }
  EdramTileTracker& tracker = impl_->ActiveTierPolicy().tile_tracker();
  for (const auto& rec : impl_->sync_scratch) {
    EdramPassDesc p{};
    if (rec.is_depth) {
      p.depth_target = EdramSurfaceDesc{
          .active = true,
          .is_depth = true,
          .cleared_before_load = false,
          .edram_base = rec.edram_base,
          .pitch_pixels = rec.pitch_pixels,
          .height_pixels = rec.height,
          .msaa_samples = rec.msaa_samples,
          .depth_format = rec.depth_format,
      };
    } else {
      p.color_targets[0] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = false,
          .edram_base = rec.edram_base,
          .pitch_pixels = rec.pitch_pixels,
          .height_pixels = rec.height,
          .msaa_samples = rec.msaa_samples,
          .color_format = rec.color_format,
      };
    }
    tracker.CommitRenderPass(p, EdramTier::kTierB_BitExactROV);
  }
  return true;
}

}  // namespace xello::gpu::metal4
