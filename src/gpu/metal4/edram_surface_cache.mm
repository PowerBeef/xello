// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "edram_manager_internal.h"
#include "xello/base/logging.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

[[nodiscard]] NSString* TileResolveEntryNameForRt(std::uint32_t rt_index) noexcept {
  switch (rt_index) {
    case 0U:
      return @"edram_tile_resolve_color";
    case 1U:
      return @"edram_tile_resolve_color_rt1";
    case 2U:
      return @"edram_tile_resolve_color_rt2";
    case 3U:
      return @"edram_tile_resolve_color_rt3";
    default:
      return @"edram_tile_resolve_color";
  }
}

}  // namespace

void EdramManager::Impl::RebuildLiveTierATileMask() noexcept {
  live_tier_a_tile_mask.fill(0ULL);
  for (const auto& rec : live_tier_a_surfaces) {
    if (rec.texture == nil || rec.texture.storageMode == MTLStorageModeMemoryless ||
        rec.tile_count == 0U) {
      continue;
    }
    SetEdramTileBitmaskRange(live_tier_a_tile_mask, rec.edram_base, rec.tile_count);
  }
}

void EdramManager::Impl::RecordLiveTierASurface(LiveTierASurfaceRecord rec) {
  if (rec.texture == nil || rec.tile_count == 0U) {
    return;
  }
  if (!rec.cleared_before_load) {
    for (const auto& existing : live_tier_a_surfaces) {
      if (existing.texture == rec.texture && existing.edram_base == rec.edram_base &&
          existing.is_depth == rec.is_depth && existing.msaa_samples == rec.msaa_samples &&
          existing.pitch_pixels == rec.pitch_pixels) {
        rec.width = std::max(rec.width, existing.width);
        rec.height = std::max(rec.height, existing.height);
        rec.tile_count = std::max(rec.tile_count, existing.tile_count);
        break;
      }
    }
  }
  // Maintain strict chronological (oldest-to-newest) ordering so MaterializeTierASurfacesToRov
  // replays newer Tier-A surfaces over older overlapping ones, and prune any prior record
  // completely superseded by rec (e.g., an older depth surface at the same base).
  EdramTileBitmask rec_bits{};
  SetEdramTileBitmaskRange(rec_bits, rec.edram_base, rec.tile_count);
  std::erase_if(live_tier_a_surfaces, [&](const LiveTierASurfaceRecord& existing) noexcept {
    return (existing.edram_base == rec.edram_base && existing.is_depth == rec.is_depth) ||
           SurfaceContainedInTileSet(existing, rec_bits);
  });
  live_tier_a_surfaces.push_back(rec);
  RebuildLiveTierATileMask();
}

void EdramManager::Impl::ClearLiveTierASurfacesInRange(std::uint32_t tile_begin,
                                                       std::uint32_t tile_count) noexcept {
  if (tile_count == 0U || live_tier_a_surfaces.empty()) {
    return;
  }
  if (tile_count >= edram_tile_count) {
    live_tier_a_surfaces.clear();
    live_tier_a_tile_mask.fill(0ULL);
    return;
  }
  if (!EdramTileRangeOverlapsBitmask(live_tier_a_tile_mask, tile_begin, tile_count)) {
    return;
  }
  EdramTileBitmask cleared_bits{};
  SetEdramTileBitmaskRange(cleared_bits, tile_begin, tile_count);
  const std::size_t erased =
      std::erase_if(live_tier_a_surfaces, [&](const LiveTierASurfaceRecord& rec) noexcept {
        return SurfaceOverlapsTileSet(rec, cleared_bits);
      });
  if (erased > 0U) {
    RebuildLiveTierATileMask();
  }
}

void EdramManager::Impl::SetTileTierAOwner(std::uint32_t tile_begin, std::uint32_t tile_count,
                                           const void* owner) noexcept {
  if (tile_count == 0U) {
    return;
  }
  if (owner == nullptr) {
    if (!EdramTileRangeOverlapsBitmask(tile_tier_a_owner_mask, tile_begin, tile_count)) {
      return;
    }
    if (tile_count >= edram_tile_count) {
      tile_tier_a_owner.fill(nullptr);
      tile_tier_a_owner_mask.fill(0ULL);
      return;
    }
    for (std::uint32_t i = 0U; i < tile_count; ++i) {
      const std::uint32_t tile = (tile_begin + i) & (edram_tile_count - 1U);
      tile_tier_a_owner[tile] = nullptr;
    }
    ClearEdramTileBitmaskRange(tile_tier_a_owner_mask, tile_begin, tile_count);
    return;
  }
  if (tile_count >= edram_tile_count) {
    tile_tier_a_owner.fill(owner);
    tile_tier_a_owner_mask.fill(~0ULL);
    return;
  }
  for (std::uint32_t i = 0U; i < tile_count; ++i) {
    const std::uint32_t tile = (tile_begin + i) & (edram_tile_count - 1U);
    tile_tier_a_owner[tile] = owner;
  }
  SetEdramTileBitmaskRange(tile_tier_a_owner_mask, tile_begin, tile_count);
}

void EdramManager::Impl::InvalidateTileTierAOwnerForTexture(const void* owner) noexcept {
  if (owner == nullptr) {
    return;
  }
  for (std::size_t w = 0U; w < tile_tier_a_owner_mask.size(); ++w) {
    std::uint64_t bits = tile_tier_a_owner_mask[w];
    while (bits != 0ULL) {
      const auto bit = static_cast<std::uint32_t>(std::countr_zero(bits));
      const std::uint32_t tile = (static_cast<std::uint32_t>(w) << 6U) + bit;
      if (tile_tier_a_owner[tile] == owner) {
        tile_tier_a_owner[tile] = nullptr;
        tile_tier_a_owner_mask[w] &= ~(1ULL << bit);
      }
      bits &= (bits - 1ULL);
    }
  }
}

bool EdramManager::Impl::EnsureColorStagingBuffer(std::size_t bytes) {
  color_staging_last_used_frame = CurrentContextFrame();
  if (bytes <= color_staging_bytes && color_staging_buf != nil) {
    return true;
  }
  @autoreleasepool {
    id<MTLDevice> device = context->impl()->device;
    if (color_staging_buf != nil) {
      context->impl()->RetireAllocation(color_staging_buf, color_staging_last_used_fence);
      color_staging_buf = nil;
      color_staging_last_used_fence = 0U;
    }
    // Geometric high-water growth (256 KiB..16 MiB) avoids incremental reallocations and
    // residency commits when transitioning across progressive RT sizes, while remaining below
    // k_edram_staging_trim_threshold_bytes (32 MiB) unless the caller genuinely requires > 16 MiB.
    constexpr std::size_t k_min_color_staging = 256ULL * 1024ULL;
    constexpr std::size_t k_geom_cap_color_staging = 16ULL * 1024ULL * 1024ULL;
    const std::size_t clamped = std::max<std::size_t>(bytes, k_min_color_staging);
    const std::size_t alloc_bytes =
        (clamped <= k_geom_cap_color_staging)
            ? std::min<std::size_t>(std::bit_ceil(clamped), k_geom_cap_color_staging)
            : xello::base::AlignUp(clamped, static_cast<std::size_t>(64ULL * 1024ULL));
    const MTLResourceOptions opts =
        MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    color_staging_buf = [device newBufferWithLength:alloc_bytes options:opts];
    if (color_staging_buf == nil) {
      color_staging_bytes = 0U;
      UpdateMemoryStats();
      return false;
    }
    color_staging_buf.label = @"Xello-eDRAM-TierSyncColorStaging";
    context->impl()->AddResidentAllocation(color_staging_buf);
    color_staging_bytes = std::max<std::size_t>(
        alloc_bytes, static_cast<std::size_t>(color_staging_buf.allocatedSize));
    UpdateMemoryStats();
    return true;
  }
}

void EdramManager::Impl::UpdateMemoryStats() noexcept {
  std::uint64_t memless_bytes = 0U;
  std::uint64_t priv_bytes = 0U;
  for (const auto& [key, surf] : surface_cache) {
    (void)key;
    if (surf.memoryless) {
      memless_bytes += surf.allocated_bytes;
    } else {
      priv_bytes += surf.allocated_bytes;
    }
  }
  stats.memoryless_resident_bytes = memless_bytes;
  stats.private_resident_bytes = priv_bytes;
  stats.staging_buffer_bytes = static_cast<std::uint64_t>(depth_staging_bytes) +
                               static_cast<std::uint64_t>(color_staging_bytes);
}

void EdramManager::Impl::TrimIdleStagingBuffers() {
  if (context == nullptr || context->impl() == nullptr) {
    return;
  }
  if (depth_staging_bytes <= k_edram_staging_trim_threshold_bytes &&
      color_staging_bytes <= k_edram_staging_trim_threshold_bytes) {
    return;
  }
  const std::uint64_t cur_frame = CurrentContextFrame();
  bool trimmed_any = false;

  if ((depth_staging_buf != nil || stencil_staging_buf != nil) &&
      depth_staging_bytes > k_edram_staging_trim_threshold_bytes &&
      cur_frame >= depth_staging_last_used_frame + k_edram_staging_idle_frames) {
    if (depth_staging_buf != nil) {
      context->impl()->RetireAllocation(depth_staging_buf, depth_staging_last_used_fence);
      depth_staging_buf = nil;
    }
    if (stencil_staging_buf != nil) {
      context->impl()->RetireAllocation(stencil_staging_buf, depth_staging_last_used_fence);
      stencil_staging_buf = nil;
    }
    depth_staging_pixels = 0U;
    depth_staging_bytes = 0U;
    depth_staging_last_used_fence = 0U;
    depth_staging_last_used_frame = 0U;
    ++stats.staging_trims;
    trimmed_any = true;
  }

  if (color_staging_buf != nil && color_staging_bytes > k_edram_staging_trim_threshold_bytes &&
      cur_frame >= color_staging_last_used_frame + k_edram_staging_idle_frames) {
    context->impl()->RetireAllocation(color_staging_buf, color_staging_last_used_fence);
    color_staging_buf = nil;
    color_staging_bytes = 0U;
    color_staging_last_used_fence = 0U;
    color_staging_last_used_frame = 0U;
    ++stats.staging_trims;
    trimmed_any = true;
  }

  if (trimmed_any) {
    stats.staging_buffer_bytes = static_cast<std::uint64_t>(depth_staging_bytes) +
                                 static_cast<std::uint64_t>(color_staging_bytes);
  }
}

void EdramManager::Impl::EvictSurfacesIfNeeded(bool reserve_one_slot) {
  TrimIdleStagingBuffers();

  const std::uint32_t cap = std::max<std::uint32_t>(config.max_cached_surfaces, 8U);
  const std::size_t count_limit =
      reserve_one_slot ? static_cast<std::size_t>(cap - 1U) : static_cast<std::size_t>(cap);
  if (stats.private_resident_bytes <= config.max_private_resident_bytes &&
      surface_cache.size() <= count_limit) {
    return;
  }
  const std::uint64_t submitted = context->LastSubmittedFenceValue();

  while (stats.private_resident_bytes > config.max_private_resident_bytes ||
         surface_cache.size() > count_limit) {
    const bool over_byte_budget =
        (stats.private_resident_bytes > config.max_private_resident_bytes);
    const bool over_count_cap = (surface_cache.size() > count_limit);

    auto oldest = surface_cache.end();
    for (auto it = surface_cache.begin(); it != surface_cache.end(); ++it) {
      if (it->second.last_used_fence > submitted) {
        // Still referenced by the current uncommitted frame; never evict mid-frame.
        continue;
      }
      if (over_byte_budget && !over_count_cap && it->second.memoryless) {
        // Memoryless transient surfaces consume 0 private UMA bytes.
        continue;
      }
      bool in_use = (it->second.texture == active_depth_texture);
      for (std::uint32_t i = 0U; i < 4U && !in_use; ++i) {
        if (it->second.texture == active_color_textures[i] ||
            it->second.texture == active_resolve_textures[i]) {
          in_use = true;
        }
      }
      if (in_use) {
        continue;
      }
      if (oldest == surface_cache.end()) {
        oldest = it;
        continue;
      }
      if (over_byte_budget && oldest->second.memoryless && !it->second.memoryless) {
        oldest = it;
        continue;
      }
      if (over_byte_budget && !oldest->second.memoryless && it->second.memoryless) {
        continue;
      }
      if (it->second.last_used_seq < oldest->second.last_used_seq) {
        oldest = it;
      }
    }
    if (oldest == surface_cache.end()) {
      break;
    }
    id<MTLTexture> evicted_tex = oldest->second.texture;
    const std::uint64_t retire_fence = oldest->second.last_used_fence;
    const std::uint64_t evicted_bytes = oldest->second.allocated_bytes;
    const bool evicted_memoryless = oldest->second.memoryless;
    if (!evicted_memoryless && evicted_tex != nil) {
      context->impl()->RetireAllocation(evicted_tex, retire_fence);
    }
    if (oldest->second.stencil_view != nil) {
      context->impl()->RetireAllocation(oldest->second.stencil_view, retire_fence);
    }
    if (evicted_tex != nil) {
      InvalidateTileTierAOwnerForTexture((__bridge const void*)evicted_tex);
      const std::size_t erased = std::erase_if(
          live_tier_a_surfaces,
          [&](const LiveTierASurfaceRecord& rec) noexcept { return rec.texture == evicted_tex; });
      if (erased > 0U) {
        RebuildLiveTierATileMask();
      }
    }
    surface_cache.erase(oldest);
    if (evicted_memoryless) {
      stats.memoryless_resident_bytes = (stats.memoryless_resident_bytes >= evicted_bytes)
                                            ? (stats.memoryless_resident_bytes - evicted_bytes)
                                            : 0U;
    } else {
      stats.private_resident_bytes = (stats.private_resident_bytes >= evicted_bytes)
                                         ? (stats.private_resident_bytes - evicted_bytes)
                                         : 0U;
    }
    ++stats.surface_evictions;
  }
}

CachedEdramSurface* EdramManager::Impl::GetOrCreateSurface(
    std::uint32_t edram_base, std::uint32_t width, std::uint32_t height, std::uint8_t sample_count,
    MTLPixelFormat pixel_format, bool is_depth, bool memoryless, std::uint32_t attachment_slot) {
  const std::uint32_t w = std::clamp(width, k_min_edram_dim, k_max_edram_dim);
  const std::uint32_t h = std::clamp(height, k_min_edram_dim, k_max_edram_dim);
  const std::uint8_t sc = (sample_count == 4U || sample_count == 2U) ? sample_count : 1U;
  const SurfaceCacheKey key{
      .edram_base = memoryless ? attachment_slot : (edram_base & (edram_tile_count - 1U)),
      .width = w,
      .height = h,
      .sample_count = sc,
      .pixel_format = static_cast<std::uint16_t>(pixel_format),
      .is_depth = is_depth,
      .memoryless = memoryless,
  };

  if (const auto it = surface_cache.find(key); it != surface_cache.end()) {
    it->second.last_used_seq = ++use_seq;
    it->second.last_used_fence = context->LastSubmittedFenceValue() + 1U;
    return &it->second;
  }

  EvictSurfacesIfNeeded(/*reserve_one_slot=*/true);

  @autoreleasepool {
    id<MTLDevice> device = context->impl()->device;
    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = (sc > 1U) ? MTLTextureType2DMultisample : MTLTextureType2D;
    desc.pixelFormat = pixel_format;
    desc.width = w;
    desc.height = h;
    desc.depth = 1U;
    desc.mipmapLevelCount = 1U;
    desc.arrayLength = 1U;
    desc.sampleCount = sc;
    desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;

    if (memoryless) {
      desc.storageMode = MTLStorageModeMemoryless;
      desc.usage = MTLTextureUsageRenderTarget;
    } else {
      desc.storageMode = MTLStorageModePrivate;
      desc.compressionType = MTLTextureCompressionTypeLossless;
      desc.allowGPUOptimizedContents = YES;
      desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      if (is_depth) {
        desc.usage |= MTLTextureUsagePixelFormatView;
      }
    }

    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (tex == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: failed to allocate {} {}x{} {}x surface (fmt={})",
                      memoryless ? "memoryless" : "private", w, h, sc,
                      static_cast<std::uint32_t>(pixel_format));
      return nullptr;
    }

    tex.label = [NSString
        stringWithFormat:@"Xello-eDRAM-%s-%s-%ux%u-%ux-b%u", is_depth ? "Depth" : "Color",
                         memoryless ? "Memoryless" : "PrivateLossless", w, h, sc, edram_base];

    const auto alloc_bytes = static_cast<std::uint64_t>([tex allocatedSize]);
    id<MTLTexture> stencil_view = nil;
    if (!memoryless) {
      context->impl()->AddResidentAllocation(tex);
      if (is_depth && pixel_format == MTLPixelFormatDepth32Float_Stencil8) {
        stencil_view = [tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
        if (stencil_view != nil) {
          stencil_view.label = @"Xello-eDRAM-X32Stencil8View";
          context->impl()->AddResidentAllocation(stencil_view);
        }
      }
    }

    if (memoryless) {
      if (is_depth) {
        ++stats.memoryless_depth_allocations;
      } else {
        ++stats.memoryless_color_allocations;
      }
    } else {
      if (is_depth) {
        ++stats.private_depth_allocations;
      } else {
        ++stats.private_color_allocations;
      }
    }

    CachedEdramSurface entry{
        .texture = tex,
        .stencil_view = stencil_view,
        .allocated_bytes = alloc_bytes,
        .last_used_seq = ++use_seq,
        .last_used_fence = context->LastSubmittedFenceValue() + 1U,
        .memoryless = memoryless,
        .is_depth = is_depth,
    };
    const auto [ins_it, inserted] = surface_cache.emplace(key, std::move(entry));
    if (!inserted) {
      if (!memoryless) {
        context->impl()->RetireAllocation(tex, 0U);
        if (stencil_view != nil) {
          context->impl()->RetireAllocation(stencil_view, 0U);
        }
      }
      return &ins_it->second;
    }
    if (memoryless) {
      stats.memoryless_resident_bytes += alloc_bytes;
    } else {
      stats.private_resident_bytes += alloc_bytes;
    }
    EvictSurfacesIfNeeded(/*reserve_one_slot=*/false);
    return &ins_it->second;
  }
}

id<MTLRenderPipelineState> EdramManager::Impl::GetOrCreateTileResolvePso(std::uint32_t rt_index) {
  if (rt_index >= 4U || resolve_library == nil || compiler == nil) {
    return nil;
  }
  const TilePsoKey key{
      .rt_index = static_cast<std::uint8_t>(rt_index),
      .sample_count = active_pass.sample_count,
      .color_formats =
          {
              static_cast<std::uint16_t>(active_color_pixel_formats[0]),
              static_cast<std::uint16_t>(active_color_pixel_formats[1]),
              static_cast<std::uint16_t>(active_color_pixel_formats[2]),
              static_cast<std::uint16_t>(active_color_pixel_formats[3]),
          },
  };
  if (const auto it = tile_psos.find(key); it != tile_psos.end()) {
    return it->second;
  }

  @autoreleasepool {
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = resolve_library;
    fn_desc.name = TileResolveEntryNameForRt(rt_index);

    MTL4TileRenderPipelineDescriptor* tile_desc = [[MTL4TileRenderPipelineDescriptor alloc] init];
    tile_desc.tileFunctionDescriptor = fn_desc;
    tile_desc.rasterSampleCount = std::max<NSUInteger>(1U, active_pass.sample_count);
    tile_desc.threadgroupSizeMatchesTileSize = YES;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if (active_color_pixel_formats[i] != MTLPixelFormatInvalid) {
        tile_desc.colorAttachments[i].pixelFormat = active_color_pixel_formats[i];
      }
    }
    tile_desc.label = [NSString
        stringWithFormat:@"Xello-EdramTileResolve-RT%u-%ux", rt_index, active_pass.sample_count];

    NSError* err = nil;
    id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:tile_desc
                                                                compilerTaskOptions:nil
                                                                              error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: tile resolve PSO build failed (RT{} {}x): {}", rt_index,
                      active_pass.sample_count,
                      (err != nil && err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }

    tile_psos.emplace(key, pso);
    ++stats.tile_pso_compilations;
    return pso;
  }
}

id<MTLComputePipelineState> EdramManager::Impl::BuildComputePso(NSString* fn_name,
                                                                NSString* label) {
  if (resolve_library == nil || compiler == nil) {
    return nil;
  }
  MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
  fn_desc.library = resolve_library;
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

bool EdramManager::Impl::EnsureDepthStagingBuffers(std::size_t pixel_count) {
  depth_staging_last_used_frame = CurrentContextFrame();
  if (pixel_count <= depth_staging_pixels && depth_staging_buf != nil &&
      stencil_staging_buf != nil) {
    return true;
  }
  @autoreleasepool {
    id<MTLDevice> device = context->impl()->device;
    if (depth_staging_buf != nil) {
      context->impl()->RetireAllocation(depth_staging_buf, depth_staging_last_used_fence);
      depth_staging_buf = nil;
    }
    if (stencil_staging_buf != nil) {
      context->impl()->RetireAllocation(stencil_staging_buf, depth_staging_last_used_fence);
      stencil_staging_buf = nil;
    }
    depth_staging_last_used_fence = 0U;

    // Geometric growth (64K..2M pixels = 320 KiB..10 MiB combined) eliminates incremental resize
    // churn across shadow/720p/1080p depth transfers while remaining well under the 32 MiB trim
    // threshold.
    constexpr std::size_t k_min_depth_pixels = 65536U;
    constexpr std::size_t k_geom_cap_depth_pixels = 2ULL * 1024ULL * 1024ULL;
    const std::size_t clamped_pixels = std::max<std::size_t>(pixel_count, k_min_depth_pixels);
    const std::size_t alloc_pixels =
        (clamped_pixels <= k_geom_cap_depth_pixels)
            ? std::min<std::size_t>(std::bit_ceil(clamped_pixels), k_geom_cap_depth_pixels)
            : xello::base::AlignUp(clamped_pixels, static_cast<std::size_t>(65536U));
    const MTLResourceOptions opts =
        MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    depth_staging_buf = [device newBufferWithLength:alloc_pixels * sizeof(float) options:opts];
    stencil_staging_buf = [device newBufferWithLength:alloc_pixels options:opts];
    if (depth_staging_buf == nil || stencil_staging_buf == nil) {
      depth_staging_buf = nil;
      stencil_staging_buf = nil;
      depth_staging_pixels = 0U;
      depth_staging_bytes = 0U;
      UpdateMemoryStats();
      return false;
    }
    depth_staging_buf.label = @"Xello-eDRAM-DepthStaging";
    stencil_staging_buf.label = @"Xello-eDRAM-StencilStaging";
    context->impl()->AddResidentAllocation(depth_staging_buf);
    context->impl()->AddResidentAllocation(stencil_staging_buf);
    depth_staging_pixels = alloc_pixels;
    depth_staging_bytes =
        std::max<std::size_t>(alloc_pixels * (sizeof(float) + 1U),
                              static_cast<std::size_t>(depth_staging_buf.allocatedSize +
                                                       stencil_staging_buf.allocatedSize));
    UpdateMemoryStats();
    return true;
  }
}

}  // namespace xello::gpu::metal4
