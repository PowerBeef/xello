// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Private Objective-C++23 internal declarations shared ONLY across
// src/gpu/metal4/edram_manager.mm and src/gpu/metal4/edram_*.mm.
// NEVER include this header from include/xello/** or pure C++23 modules.

#pragma once

#include "xello/gpu/metal4/edram_manager.h"

#include "metal4_internal.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/texture_cache.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace xello::gpu::metal4 {

inline constexpr std::uint32_t k_min_edram_dim = 1U;
inline constexpr std::uint32_t k_max_edram_dim = 4096U;
inline constexpr std::uint32_t k_depth_staging_pitch_align = 64U;
inline constexpr std::uint32_t k_color_staging_row_align = 256U;
inline constexpr std::size_t k_edram_staging_trim_threshold_bytes = 32ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t k_edram_staging_idle_frames = 120ULL;

struct alignas(16) EdramTierSyncParams {
  std::uint32_t edram_base = 0U;
  std::uint32_t edram_pitch_tiles = 1U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;

  std::uint32_t msaa_samples = 0U;  // 0=1x, 1=2x, 2=4x
  std::uint32_t format = 0U;        // ColorRenderTargetFormat or DepthRenderTargetFormat
  std::uint32_t mtl_pixel_format_kind = 0U;
  std::uint32_t buffer_pitch_pixels = 0U;

  std::uint32_t y_offset = 0U;  // Starting surface pixel row for partial tile-band sync
  std::uint32_t pad0 = 0U;
  std::uint32_t pad1 = 0U;
  std::uint32_t pad2 = 0U;
};
static_assert(sizeof(EdramTierSyncParams) == 48U, "EdramTierSyncParams MSL layout mismatch");

struct alignas(16) EdramTierSyncCombinedMsaaParams {
  EdramTierSyncParams color{};
  EdramTierSyncParams depth{};
};
static_assert(sizeof(EdramTierSyncCombinedMsaaParams) == 96U,
              "EdramTierSyncCombinedMsaaParams MSL layout mismatch");

struct alignas(16) EdramDepthRectClearParams {
  float clear_depth = 1.0F;
  std::uint32_t clear_stencil = 0U;
  std::uint32_t pad0 = 0U;
  std::uint32_t pad1 = 0U;
};
static_assert(sizeof(EdramDepthRectClearParams) == 16U,
              "EdramDepthRectClearParams MSL layout mismatch");

[[nodiscard]] inline std::uint32_t MtlColorFormatKind(MTLPixelFormat fmt,
                                                      std::uint32_t* out_bpp) noexcept {
  switch (fmt) {
    case MTLPixelFormatRGBA8Unorm:
      *out_bpp = 4U;
      return 0U;
    case MTLPixelFormatRGB10A2Unorm:
      *out_bpp = 4U;
      return 1U;
    case MTLPixelFormatRGBA16Float:
      *out_bpp = 8U;
      return 2U;
    case MTLPixelFormatRG16Float:
      *out_bpp = 4U;
      return 3U;
    case MTLPixelFormatR32Float:
      *out_bpp = 4U;
      return 4U;
    case MTLPixelFormatRG32Float:
      *out_bpp = 8U;
      return 5U;
    default:
      *out_bpp = 4U;
      return 0U;
  }
}

struct LiveTierASurfaceRecord {
  id<MTLTexture> texture = nil;
  id<MTLTexture> stencil_view = nil;
  std::uint32_t edram_base = 0U;
  std::uint32_t tile_count = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint32_t pitch_pixels = 0U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  bool is_depth = false;
  bool cleared_before_load = false;
  ColorRenderTargetFormat color_format = ColorRenderTargetFormat::k_8_8_8_8;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24S8;
};

using EdramTileBitmask = std::array<std::uint64_t, edram_tile_count / 64U>;

template <typename Fn>
inline void ForEachEdramTileBitmaskWord(std::uint32_t tile_begin, std::uint32_t tile_count,
                                        Fn&& fn) noexcept {
  if (tile_count == 0U) {
    return;
  }
  const auto visit_span = [&](std::uint32_t lo, std::uint32_t hi) noexcept -> bool {
    const std::uint32_t first_word = lo >> 6U;
    const std::uint32_t last_word = (hi - 1U) >> 6U;
    const std::uint64_t first_mask = ~0ULL << (lo & 63U);
    const std::uint64_t last_mask = ~0ULL >> (63U - ((hi - 1U) & 63U));
    if (first_word == last_word) {
      return fn(first_word, first_mask & last_mask);
    }
    if (!fn(first_word, first_mask)) {
      return false;
    }
    for (std::uint32_t w = first_word + 1U; w < last_word; ++w) {
      if (!fn(w, ~0ULL)) {
        return false;
      }
    }
    return fn(last_word, last_mask);
  };
  if (tile_count >= edram_tile_count) {
    (void)visit_span(0U, edram_tile_count);
    return;
  }
  const std::uint32_t start = tile_begin & (edram_tile_count - 1U);
  const std::uint32_t first_len = std::min(tile_count, edram_tile_count - start);
  if (!visit_span(start, start + first_len)) {
    return;
  }
  if (first_len < tile_count) {
    (void)visit_span(0U, tile_count - first_len);
  }
}

inline void SetEdramTileBitmaskRange(EdramTileBitmask& bits, std::uint32_t tile_begin,
                                     std::uint32_t tile_count) noexcept {
  ForEachEdramTileBitmaskWord(tile_begin, tile_count,
                              [&](std::uint32_t word_idx, std::uint64_t word_mask) noexcept {
                                bits[word_idx] |= word_mask;
                                return true;
                              });
}

inline void ClearEdramTileBitmaskRange(EdramTileBitmask& bits, std::uint32_t tile_begin,
                                       std::uint32_t tile_count) noexcept {
  ForEachEdramTileBitmaskWord(tile_begin, tile_count,
                              [&](std::uint32_t word_idx, std::uint64_t word_mask) noexcept {
                                bits[word_idx] &= ~word_mask;
                                return true;
                              });
}

[[nodiscard]] inline bool EdramTileRangeOverlapsBitmask(const EdramTileBitmask& bits,
                                                        std::uint32_t tile_begin,
                                                        std::uint32_t tile_count) noexcept {
  bool overlaps = false;
  ForEachEdramTileBitmaskWord(tile_begin, tile_count,
                              [&](std::uint32_t word_idx, std::uint64_t word_mask) noexcept {
                                if ((bits[word_idx] & word_mask) != 0ULL) {
                                  overlaps = true;
                                  return false;
                                }
                                return true;
                              });
  return overlaps;
}

[[nodiscard]] inline bool EdramTileRangeContainedInBitmask(const EdramTileBitmask& bits,
                                                           std::uint32_t tile_begin,
                                                           std::uint32_t tile_count) noexcept {
  bool contained = true;
  ForEachEdramTileBitmaskWord(tile_begin, tile_count,
                              [&](std::uint32_t word_idx, std::uint64_t word_mask) noexcept {
                                if ((~bits[word_idx] & word_mask) != 0ULL) {
                                  contained = false;
                                  return false;
                                }
                                return true;
                              });
  return contained;
}

[[nodiscard]] inline bool SurfaceContainedInTileSet(const LiveTierASurfaceRecord& rec,
                                                    const EdramTileBitmask& target_bits) noexcept {
  if (rec.texture == nil || rec.tile_count == 0U) {
    return true;
  }
  return EdramTileRangeContainedInBitmask(target_bits, rec.edram_base, rec.tile_count);
}

[[nodiscard]] inline bool SurfaceOverlapsTileSet(const LiveTierASurfaceRecord& rec,
                                                 const EdramTileBitmask& target_bits) noexcept {
  if (rec.texture == nil || rec.tile_count == 0U) {
    return false;
  }
  return EdramTileRangeOverlapsBitmask(target_bits, rec.edram_base, rec.tile_count);
}

struct SyncRowRange {
  std::uint32_t y_begin = 0U;
  std::uint32_t y_count = 0U;
};

[[nodiscard]] inline SyncRowRange ComputeSyncRowRange(
    std::uint32_t edram_base, std::uint32_t pitch_tiles, std::uint32_t surface_height_px,
    MsaaSamples msaa, std::uint32_t sync_tile_begin, std::uint32_t sync_tile_end) noexcept {
  if (surface_height_px == 0U || pitch_tiles == 0U) {
    return {};
  }
  if (sync_tile_begin >= sync_tile_end || sync_tile_end > edram_tile_count) {
    return SyncRowRange{.y_begin = 0U, .y_count = surface_height_px};
  }
  const std::uint32_t tile_h_px = (msaa == MsaaSamples::k1X) ? 16U : 8U;
  const std::uint32_t height_tiles =
      std::max<std::uint32_t>(1U, (surface_height_px + tile_h_px - 1U) / tile_h_px);
  const std::uint32_t surf_base = edram_base & (edram_tile_count - 1U);
  const std::uint32_t surf_tiles = pitch_tiles * height_tiles;
  if ((surf_base + surf_tiles) > edram_tile_count) {
    return SyncRowRange{.y_begin = 0U, .y_count = surface_height_px};
  }
  const std::uint32_t surf_end = surf_base + surf_tiles;
  const std::uint32_t ov_begin = std::max(surf_base, sync_tile_begin);
  const std::uint32_t ov_end = std::min(surf_end, sync_tile_end);
  if (ov_begin >= ov_end) {
    return {};
  }
  const std::uint32_t first_tile_row = (ov_begin - surf_base) / pitch_tiles;
  const std::uint32_t last_tile_row = (ov_end - 1U - surf_base) / pitch_tiles;
  const std::uint32_t y_begin = std::min(first_tile_row * tile_h_px, surface_height_px);
  const std::uint32_t y_end = std::min((last_tile_row + 1U) * tile_h_px, surface_height_px);
  if (y_begin >= y_end) {
    return {};
  }
  return SyncRowRange{.y_begin = y_begin, .y_count = y_end - y_begin};
}

[[nodiscard]] inline bool SurfaceHasResidentTierTiles(const EdramTileTracker& tracker,
                                                      const EdramSurfaceDesc& surf,
                                                      EdramTier tier) noexcept {
  if (!surf.active || surf.cleared_before_load) {
    return false;
  }
  const std::uint32_t n = std::min(surf.TileCount(), edram_tile_count);
  for (std::uint32_t i = 0U; i < n; ++i) {
    const std::uint32_t tile = (surf.edram_base + i) & (edram_tile_count - 1U);
    const TileOwnership& cur = tracker.tile(tile);
    if (cur.role != TileRole::kFree && cur.resident_tier == tier) {
      return true;
    }
  }
  return false;
}

struct SurfaceCacheKey {
  std::uint32_t edram_base = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint8_t sample_count = 1U;
  std::uint16_t pixel_format = 0U;
  bool is_depth = false;
  bool memoryless = false;

  [[nodiscard]] constexpr bool operator==(const SurfaceCacheKey&) const noexcept = default;
};

struct SurfaceCacheKeyHash {
  [[nodiscard]] std::size_t operator()(const SurfaceCacheKey& k) const noexcept {
    std::size_t h = std::hash<std::uint32_t>{}(k.edram_base);
    h ^= (static_cast<std::size_t>(k.width) << 16U) | static_cast<std::size_t>(k.height);
    const std::uint32_t meta = static_cast<std::uint32_t>(k.pixel_format) |
                               (static_cast<std::uint32_t>(k.sample_count) << 16U) |
                               (k.is_depth ? (1U << 24U) : 0U) | (k.memoryless ? (1U << 25U) : 0U);
    h ^= std::hash<std::uint32_t>{}(meta) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

struct TilePsoKey {
  std::uint8_t rt_index = 0U;
  std::uint8_t sample_count = 1U;
  std::array<std::uint16_t, 4U> color_formats{};

  [[nodiscard]] constexpr bool operator==(const TilePsoKey&) const noexcept = default;
};

struct TilePsoKeyHash {
  [[nodiscard]] std::size_t operator()(const TilePsoKey& k) const noexcept {
    std::uint64_t packed = static_cast<std::uint64_t>(k.rt_index) |
                           (static_cast<std::uint64_t>(k.sample_count) << 8U) |
                           (static_cast<std::uint64_t>(k.color_formats[0]) << 16U) |
                           (static_cast<std::uint64_t>(k.color_formats[1]) << 32U) |
                           (static_cast<std::uint64_t>(k.color_formats[2]) << 48U);
    packed ^= std::hash<std::uint16_t>{}(k.color_formats[3]) + 0x9E3779B97F4A7C15ULL;
    return std::hash<std::uint64_t>{}(packed);
  }
};

struct CachedEdramSurface {
  id<MTLTexture> texture = nil;
  id<MTLTexture> stencil_view = nil;  // X32_Stencil8 view for MSAA depth compute reads
  std::uint64_t allocated_bytes = 0U;
  std::uint64_t last_used_seq = 0U;
  std::uint64_t last_used_fence = 0U;
  bool memoryless = false;
  bool is_depth = false;
  bool initialized = false;
};

struct EdramManager::Impl {
  bool initialized = false;
  EdramManagerConfig config{};
  Metal4Context* context = nullptr;
  xello::memory::Memory* memory = nullptr;
  EdramRovEngine* rov_engine = nullptr;
  Metal4BarrierTracker* barrier_tracker = nullptr;
  TextureCache* texture_cache = nullptr;

  EdramTierPolicy own_tier_policy{};
  EdramActivePassInfo active_pass{};
  EdramPassDesc active_pass_desc{};
  EdramManagerStats stats{};

  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> resolve_library = nil;
  id<MTLComputePipelineState> depth_resolve_1x_pso = nil;
  id<MTLComputePipelineState> depth_resolve_msaa_pso = nil;
  id<MTLComputePipelineState> depth_resolve_buf_pso = nil;
  id<MTLComputePipelineState> depth_upload_pso = nil;

  // Lazily compiled Tier-A <-> Tier-B 10 MiB raw eDRAM synchronization compute & MSAA unpack PSOs.
  id<MTLLibrary> tier_sync_library = nil;
  id<MTLComputePipelineState> sync_tier_a_color_1x_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_tier_a_color_msaa_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_tier_a_depth_buf_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_tier_a_depth_msaa_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_rov_to_tier_a_color_buf_pso = nil;
  id<MTLComputePipelineState> sync_rov_to_tier_a_depth_buf_pso = nil;
  std::unordered_map<std::uint32_t, id<MTLRenderPipelineState>> sync_rov_to_tier_a_color_msaa_psos;
  std::unordered_map<std::uint32_t, id<MTLRenderPipelineState>>
      sync_rov_to_tier_a_color_depth_msaa_psos;
  std::array<id<MTLRenderPipelineState>, 2U> sync_rov_to_tier_a_depth_msaa_psos{};
  std::array<id<MTLRenderPipelineState>, 3U> depth_rect_clear_psos{};
  id<MTLDepthStencilState> sync_msaa_depth_write_dss = nil;
  std::array<MTL4RenderPassDescriptor*, 2U> msaa_unpack_rp_descs{};
  std::array<MTL4RenderPassDescriptor*, 3U> depth_rect_clear_rp_descs{};

  std::unordered_map<TilePsoKey, id<MTLRenderPipelineState>, TilePsoKeyHash> tile_psos;
  std::unordered_map<SurfaceCacheKey, CachedEdramSurface, SurfaceCacheKeyHash> surface_cache;
  std::vector<LiveTierASurfaceRecord> live_tier_a_surfaces;
  std::vector<LiveTierASurfaceRecord> sync_scratch;
  std::vector<SyncRowRange> sync_row_ranges;
  std::vector<LiveTierASurfaceRecord> retained_tier_a_surfaces;
  // Exact per-tile Tier-A backing MTLTexture pointer identity (never dereferenced; cleared on
  // Tier-B claim, ClearSurface/ClearTiles, ResetTileTracker, eviction, and Shutdown). Ensures
  // partial-row UnpackRovToTierASurfaces only preserves rows still owned by the exact same texture.
  std::array<const void*, edram_tile_count> tile_tier_a_owner{};
  // Exact 2048-bit summary masks (32 x uint64_t) for O(1) word-level overlap checks on every
  // continued Tier-B ROV draw: live_tier_a_tile_mask is the union of all non-memoryless records in
  // live_tier_a_surfaces, and tile_tier_a_owner_mask marks all non-null tile_tier_a_owner slots.
  EdramTileBitmask live_tier_a_tile_mask{};
  EdramTileBitmask tile_tier_a_owner_mask{};
  std::uint64_t use_seq = 0U;

  // Pre-allocated per-MSAA-count MTL4RenderPassDescriptors (0=1x, 1=2x, 2=4x; zero steady-state
  // Obj-C allocs, and avoids macOS 27 setSamplePositions:nullptr count:0 failing to clear custom
  // MSAA sample positions when transitioning 4x -> 1x).
  std::array<MTL4RenderPassDescriptor*, 3U> render_pass_descs{};
  MTL4RenderPassDescriptor* render_pass_desc = nil;
  std::array<id<MTLTexture>, 4U> active_color_textures{};
  std::array<id<MTLTexture>, 4U> active_resolve_textures{};
  std::array<MTLPixelFormat, 4U> active_color_pixel_formats = {
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
  };
  id<MTLTexture> active_depth_texture = nil;
  id<MTLTexture> active_depth_stencil_view = nil;

  // Reusable staging buffers for unified compute depth resolve/upload & Tier-B->Tier-A color
  // unpack (zero steady-state per-transfer allocation).
  id<MTLBuffer> depth_staging_buf = nil;
  id<MTLBuffer> stencil_staging_buf = nil;
  std::size_t depth_staging_pixels = 0U;
  std::size_t depth_staging_bytes = 0U;
  std::uint64_t depth_staging_last_used_fence = 0U;
  std::uint64_t depth_staging_last_used_frame = 0U;
  id<MTLBuffer> color_staging_buf = nil;
  std::size_t color_staging_bytes = 0U;
  std::uint64_t color_staging_last_used_fence = 0U;
  std::uint64_t color_staging_last_used_frame = 0U;

  [[nodiscard]] std::uint64_t CurrentContextFrame() const noexcept {
    return (context != nullptr && context->impl() != nullptr)
               ? context->impl()->stat_frames_begun.load(std::memory_order_relaxed)
               : 0U;
  }

  [[nodiscard]] EdramTierPolicy& ActiveTierPolicy() noexcept {
    return (rov_engine != nullptr) ? rov_engine->tier_policy() : own_tier_policy;
  }

  [[nodiscard]] const EdramTierPolicy& ActiveTierPolicy() const noexcept {
    return (rov_engine != nullptr) ? rov_engine->tier_policy() : own_tier_policy;
  }

  // Surface cache, staging buffers, tile ownership & resolve PSOs (edram_surface_cache.mm).
  void RebuildLiveTierATileMask() noexcept;
  void RecordLiveTierASurface(LiveTierASurfaceRecord rec);
  void ClearLiveTierASurfacesInRange(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept;
  void SetTileTierAOwner(std::uint32_t tile_begin, std::uint32_t tile_count,
                         const void* owner) noexcept;
  void InvalidateTileTierAOwnerForTexture(const void* owner) noexcept;
  bool EnsureColorStagingBuffer(std::size_t bytes);
  bool EnsureDepthStagingBuffers(std::size_t pixel_count);
  void UpdateMemoryStats() noexcept;
  void TrimIdleStagingBuffers();
  void EvictSurfacesIfNeeded(bool reserve_one_slot = false);
  CachedEdramSurface* GetOrCreateSurface(std::uint32_t edram_base, std::uint32_t width,
                                         std::uint32_t height, std::uint8_t sample_count,
                                         MTLPixelFormat pixel_format, bool is_depth,
                                         bool memoryless, std::uint32_t attachment_slot = 0U);
  id<MTLRenderPipelineState> GetOrCreateTileResolvePso(std::uint32_t rt_index);
  id<MTLComputePipelineState> BuildComputePso(NSString* fn_name, NSString* label);

  // Tier-A <-> Tier-B synchronization & depth clear/resolve/upload pipelines (edram_tier_sync.mm).
  id<MTLComputePipelineState> BuildComputePsoFromLibrary(id<MTLLibrary> lib, NSString* fn_name,
                                                         NSString* label);
  bool EnsureTierSyncPipelines();
  id<MTLRenderPipelineState> GetOrCreateMsaaColorUnpackPso(std::uint8_t sample_count,
                                                           MTLPixelFormat fmt);
  id<MTLRenderPipelineState> GetOrCreateMsaaColorDepthUnpackPso(std::uint8_t sample_count,
                                                                MTLPixelFormat fmt);
  id<MTLRenderPipelineState> GetOrCreateMsaaDepthUnpackPso(std::uint8_t sample_count);
  id<MTLRenderPipelineState> GetOrCreateDepthRectClearPso(std::uint8_t sample_count);
  bool ClearDepthTextureRect(id<MTLTexture> depth_tex, std::uint32_t rect_x, std::uint32_t rect_y,
                             std::uint32_t rect_width, std::uint32_t rect_height,
                             float clear_depth_value, std::uint8_t clear_stencil_value,
                             Metal4BarrierTracker* barrier_tracker);
  bool MaterializeTierASurfacesToRov(const EdramPassDesc& incoming_desc,
                                     const EdramTierDecision& decision, bool materialize_all);
  bool UnpackRovToTierASurfaces(const EdramPassDesc& incoming_desc,
                                const EdramTierDecision& decision,
                                const std::array<bool, 4U>& unpack_color_mask, bool unpack_depth,
                                const std::array<bool, 4U>& color_first_init, bool depth_first_init,
                                std::uint32_t width, std::uint32_t height);
};

}  // namespace xello::gpu::metal4
