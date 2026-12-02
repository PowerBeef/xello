// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace xello::gpu::metal4 {
namespace {

constexpr std::uint64_t k_mib = 1024ULL * 1024ULL;

bool RequireLiveMetal4Device() {
  const auto caps = ProbeMetal4Capabilities();
  if (!caps.has_device) {
    const char* req = std::getenv("XELLO_REQUIRE_GPU");
    if (req != nullptr && std::string_view(req) == "1") {
      FAIL("XELLO_REQUIRE_GPU=1 set, but MTLCreateSystemDefaultDevice() returned nil.");
    }
    return false;
  }
  REQUIRE(caps.supports_apple9);
  REQUIRE(caps.supports_metal4);
  REQUIRE(caps.MeetsMinimumFloor());
  return true;
}

class ScopedTextureBudgetCVarGuard {
 public:
  ScopedTextureBudgetCVarGuard() {
    RegisterTextureCacheCVars();
    const auto prev =
        xello::base::CVarRegistry::Instance().Get<std::uint64_t>("gpu.texture_cache_budget_mib");
    if (prev.has_value()) {
      prev_mib_ = *prev;
    }
  }

  ~ScopedTextureBudgetCVarGuard() {
    (void)xello::base::CVarRegistry::Instance().Set<std::uint64_t>(
        "gpu.texture_cache_budget_mib", prev_mib_, xello::base::CVarSource::kRuntimeOverride);
  }

  ScopedTextureBudgetCVarGuard(const ScopedTextureBudgetCVarGuard&) = delete;
  ScopedTextureBudgetCVarGuard& operator=(const ScopedTextureBudgetCVarGuard&) = delete;

 private:
  std::uint64_t prev_mib_ = 1536ULL;
};

[[nodiscard]] TextureFetchConstant MakeTexFetchConst2D(std::uint32_t base_phys, std::uint32_t width,
                                                       std::uint32_t height, TextureFormat fmt,
                                                       Endian endian, bool tiled,
                                                       std::uint32_t pitch_tiles = 0U,
                                                       std::uint32_t swizzle = 0x688U) {
  TextureFetchConstant tfc{};
  tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | ((pitch_tiles & 0x1FFU) << 22U) |
                 (tiled ? (1U << 31U) : 0U);
  tfc.words[1] = static_cast<std::uint32_t>(fmt) | (static_cast<std::uint32_t>(endian) << 6U) |
                 ((base_phys >> 12U) << 12U);
  tfc.words[2] = ((width - 1U) & 0x1FFFU) | (((height - 1U) & 0x1FFFU) << 13U);
  tfc.words[3] = PackTextureFetchSwizzle(swizzle) | (2U << 23U);
  tfc.words[4] = 0U;
  tfc.words[5] = (static_cast<std::uint32_t>(TextureDimension::k2D) << 9U);
  return tfc;
}

}  // namespace

TEST_CASE("Sprint 9 UMA LRU config defaults, telemetry structs & dynamic CVar budget clamping",
          "[gpu][metal4][sprint9]") {
  const Metal4ContextConfig ctx_cfg{};
  CHECK(ctx_cfg.texture_view_pool_capacity == 16384U);

  const TextureCacheConfig tc_cfg{};
  CHECK(tc_cfg.max_cached_textures == 4096U);
  CHECK(tc_cfg.max_cache_bytes == 1536ULL * k_mib);

  const EdramManagerConfig edram_cfg{};
  CHECK(edram_cfg.max_cached_surfaces == 64U);
  CHECK(edram_cfg.max_private_resident_bytes == 384ULL * k_mib);

  const Metal4ContextStats default_ctx_stats{};
  CHECK(default_ctx_stats.active_persistent_view_slots == 0U);
  CHECK(default_ctx_stats.free_persistent_view_slots == 0U);
  CHECK(default_ctx_stats.pending_deferred_retirements == 0U);

  const EdramStats default_edram_stats{};
  CHECK(default_edram_stats.surface_evictions == 0U);
  CHECK(default_edram_stats.staging_buffer_bytes == 0U);
  CHECK(default_edram_stats.staging_trims == 0U);

  Metal4Context uninit_ctx;
  CHECK(uninit_ctx.PersistentViewSlotCapacity() == 0U);
  CHECK(uninit_ctx.ActivePersistentViewSlotCount() == 0U);
  CHECK(uninit_ctx.FreePersistentViewSlotCount() == 0U);
  CHECK(uninit_ctx.PendingRetirementCount() == 0U);
  CHECK(uninit_ctx.Stats().pending_deferred_retirements == 0U);

  TextureCache uninit_tc;
  CHECK(uninit_tc.ResidentBytes() == 0U);
  CHECK(uninit_tc.StagingBufferBytes() == 0U);
  CHECK(uninit_tc.MaxCachedTextures() == 4096U);

  EdramManager uninit_em;
  CHECK(uninit_em.PrivateResidentBytes() == 0U);
  CHECK(uninit_em.StagingBufferBytes() == 0U);
  CHECK(uninit_em.Stats().surface_evictions == 0U);

  ScopedTextureBudgetCVarGuard budget_guard;
  auto& reg = xello::base::CVarRegistry::Instance();
  REQUIRE(reg.Set<std::uint64_t>("gpu.texture_cache_budget_mib", 16ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredTextureCacheBudgetBytes() == 64ULL * k_mib);
  CHECK(uninit_tc.MaxCacheBytes() == 64ULL * k_mib);

  REQUIRE(reg.Set<std::uint64_t>("gpu.texture_cache_budget_mib", 16384ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredTextureCacheBudgetBytes() == 8192ULL * k_mib);
  CHECK(uninit_tc.MaxCacheBytes() == 8192ULL * k_mib);

  REQUIRE(reg.Set<std::uint64_t>("gpu.texture_cache_budget_mib", 128ULL,
                                 xello::base::CVarSource::kRuntimeOverride));
  CHECK(GetConfiguredTextureCacheBudgetBytes() == 128ULL * k_mib);
  CHECK(uninit_tc.MaxCacheBytes() == 128ULL * k_mib);
}

TEST_CASE(
    "Sprint 9 MTLTextureViewPool zero-retention retirement, capacity clamp & idle staging trim",
    "[gpu][metal4][sprint9]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  CHECK(ctx.PersistentViewSlotCapacity() == 8192U);
  CHECK(ctx.ActivePersistentViewSlotCount() == 0U);
  CHECK(ctx.FreePersistentViewSlotCount() == 8192U);
  CHECK(ctx.Stats().active_persistent_view_slots == 0U);
  CHECK(ctx.Stats().free_persistent_view_slots == 8192U);
  CHECK(ctx.Stats().pending_deferred_retirements == 0U);

  const std::uint64_t baseline_residency = ctx.ResidencySetAllocationCount();

  // Verify TextureCache::Initialize clamps oversized max_cached_textures to
  // persistent_view_capacity - 64 (8192 - 64 = 8128).
  {
    TextureCache clamped_tc;
    TextureCacheConfig over_cfg{};
    over_cfg.max_cached_textures = 12000U;
    REQUIRE(clamped_tc.Initialize(&ctx, &memory, over_cfg));
    CHECK(clamped_tc.MaxCachedTextures() == ctx.PersistentViewSlotCapacity() - 64U);
    clamped_tc.Shutdown();
  }

  TextureCache tc;
  TextureCacheConfig cfg{};
  cfg.max_cache_bytes = 256ULL * k_mib;
  cfg.max_cached_textures = 4096U;
  REQUIRE(tc.Initialize(&ctx, &memory, cfg));
  CHECK(tc.MaxCachedTextures() == 4096U);

  Metal4BarrierTracker bt;

  // Frame 1: Upload an 8192x4096 BC2 (DXT2_3) texture requiring 32 MiB (> 16 MiB) of
  // linear_staging_buf to exercise transient staging spike allocation & idle shrink.
  constexpr std::uint32_t k_big_bc_phys = 0x02000000U;
  std::memset(memory.TranslatePhysical(k_big_bc_phys), 0x5AU, 64U * 1024U);
  const TextureFetchConstant big_bc_tfc = MakeTexFetchConst2D(
      k_big_bc_phys, 8192U, 4096U, TextureFormat::k_DXT2_3, Endian::k8in32, /*tiled=*/true);

  REQUIRE(ctx.BeginFrame());
  bt.BeginCommandBuffer();
  const TextureResolveResult big_res = tc.ResolveTexture(big_bc_tfc, &bt);
  REQUIRE(big_res.ok);
  CHECK(big_res.texture_resource_id != 0U);
  CHECK(tc.StagingBufferBytes() >= 32ULL * k_mib);
  bt.EndCommandBuffer();
  std::uint64_t last_fence = ctx.EndAndCommitFrame();
  REQUIRE(last_fence > 0U);

  // Run 120 consecutive low-usage frames (0 bytes BC staging usage -> uncompressed 32x32 hit)
  // and verify linear_staging_buf (> 16 MiB) trims cleanly via RetireAllocation on frame 120.
  constexpr std::uint32_t k_small_phys = 0x01000000U;
  const TextureFetchConstant small_tfc = MakeTexFetchConst2D(
      k_small_phys, 32U, 32U, TextureFormat::k_8_8_8_8, Endian::k8in32, /*tiled=*/true);
  for (std::uint32_t f = 0U; f < 120U; ++f) {
    REQUIRE(ctx.BeginFrame());
    bt.BeginCommandBuffer();
    const TextureResolveResult sres = tc.ResolveTexture(small_tfc, &bt);
    REQUIRE(sres.ok);
    if (f < 119U) {
      CHECK(tc.StagingBufferBytes() >= 32ULL * k_mib);
    }
    bt.EndCommandBuffer();
    last_fence = ctx.EndAndCommitFrame();
  }

  CHECK(tc.StagingBufferBytes() == 0U);
  CHECK(tc.Stats().staging_trims >= 1U);

  ctx.WaitForIdle(5000U);
  (void)ctx.DrainCompletedRetirements();
  CHECK(ctx.Stats().pending_deferred_retirements == 0U);
  CHECK(ctx.Stats().active_persistent_view_slots == tc.Stats().cached_texture_count);

  tc.ClearAll();
  ctx.WaitForIdle(5000U);
  (void)ctx.DrainCompletedRetirements();

  const Metal4ContextStats post_stats = ctx.Stats();
  CHECK(post_stats.active_persistent_view_slots == 0U);
  CHECK(post_stats.free_persistent_view_slots == ctx.PersistentViewSlotCapacity());
  CHECK(post_stats.pending_deferred_retirements == 0U);
  CHECK(ctx.ResidencySetAllocationCount() == baseline_residency);

  tc.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 9 TextureCache 4500-texture streaming + Bink 1280x720 YUY2/k_8 ring-buffer soak "
          "under 128 MiB budget",
          "[gpu][metal4][sprint9]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  const std::uint64_t baseline_residency = ctx.ResidencySetAllocationCount();
  const std::uint64_t fallback_view_id = ctx.TextureViewPoolBaseResourceId();

  TextureCache tc;
  TextureCacheConfig cfg{};
  cfg.max_cache_bytes = 128ULL * k_mib;
  cfg.max_cached_textures = 4096U;
  REQUIRE(tc.Initialize(&ctx, &memory, cfg));
  REQUIRE(tc.MaxCacheBytes() == 128ULL * k_mib);
  REQUIRE(tc.MaxCachedTextures() == 4096U);

  Metal4BarrierTracker bt;

  // Set up a 4-slot Bink 1280x720 video ring buffer in guest physical RAM:
  //   - 1280x720 linear YUY2 (`k_Cr_Y1_Cb_Y0_REP`, pitch_tiles = 40 -> 2560 B/row)
  //   - 1280x720 linear k_8 luma (`k_8`, pitch_tiles = 40 -> 1280 B/row)
  //   - 640x360  linear k_8 chroma (`k_8`, pitch_tiles = 24 -> 768 B/row 256B-aligned!)
  constexpr std::uint32_t k_bink_ring_slots = 4U;
  constexpr std::uint32_t k_bink_yuy2_base = 0x10000000U;
  constexpr std::uint32_t k_bink_yuy2_stride = 0x00200000U;  // 2 MiB per slot
  constexpr std::uint32_t k_bink_yuy2_bytes = 1280U * 720U * 2U;

  constexpr std::uint32_t k_bink_y_base = 0x10800000U;
  constexpr std::uint32_t k_bink_y_stride = 0x00100000U;  // 1 MiB per slot
  constexpr std::uint32_t k_bink_y_bytes = 1280U * 720U;

  constexpr std::uint32_t k_bink_c_base = 0x10C00000U;
  constexpr std::uint32_t k_bink_c_stride = 0x00080000U;  // 512 KiB per slot
  constexpr std::uint32_t k_bink_c_bytes = 768U * 360U;

  // Stream 4,500 unique textures across 90 multi-frame BeginFrame/EndAndCommitFrame cycles
  // (50 unique textures per frame + dirty Bink YUY2 + Y + Cb ring-buffer frames each frame):
  //   - Indices [0 .. 4149]: 4,150 unique 32x32 RGBA8 textures (pushes cached_texture_count past
  //     the old 1,024 limit all the way to the 4,096 ceiling!).
  //   - Indices [4150 .. 4499]: 350 unique 512x256 RGBA8 textures (~512 KiB each = ~175 MiB,
  //     forcing heavy 128 MiB byte-budget LRU eviction alongside Bink ring-buffer re-uploads!).
  constexpr std::uint32_t k_total_unique_textures = 4500U;
  constexpr std::uint32_t k_frames = 90U;
  constexpr std::uint32_t k_unique_per_frame = k_total_unique_textures / k_frames;
  static_assert(k_frames * k_unique_per_frame == k_total_unique_textures);

  constexpr std::uint32_t k_small_stream_base = 0x01000000U;
  constexpr std::uint32_t k_large_stream_base = 0x03000000U;
  constexpr std::uint32_t k_large_stream_stride = 0x00080000U;  // 512 KiB

  std::uint64_t peak_cached_textures = 0U;
  std::uint32_t tex_cursor = 0U;

  for (std::uint32_t frame = 0U; frame < k_frames; ++frame) {
    REQUIRE(ctx.BeginFrame());
    bt.BeginCommandBuffer();
    const std::uint64_t cur_fence = ctx.NextCommitFenceValue();

    // 1. Simulate decoded Bink 1280x720 YUY2 & k_8 frame written into ring-buffer slot.
    const std::uint32_t ring_idx = frame % k_bink_ring_slots;
    const std::uint32_t yuy2_phys = k_bink_yuy2_base + (ring_idx * k_bink_yuy2_stride);
    const std::uint32_t y_phys = k_bink_y_base + (ring_idx * k_bink_y_stride);
    const std::uint32_t c_phys = k_bink_c_base + (ring_idx * k_bink_c_stride);

    // Mutate guest RAM & mark 4 KiB dirty pages so FEAT_CRC32 detects real new Bink frame data.
    auto* yuy2_ptr = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(yuy2_phys));
    auto* y_ptr = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(y_phys));
    auto* c_ptr = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(c_phys));
    yuy2_ptr[frame % 256U] = 0x80108010U ^ (frame * 0x01030507U);
    y_ptr[frame % 256U] = 0x10203040U ^ (frame * 0x11111111U);
    c_ptr[frame % 256U] = 0x80808080U ^ (frame * 0x03050709U);
    memory.dirty_tracker().MarkRangeDirty(yuy2_phys, 4096U);
    memory.dirty_tracker().MarkRangeDirty(y_phys, 4096U);
    memory.dirty_tracker().MarkRangeDirty(c_phys, 4096U);

    const TextureFetchConstant bink_yuy2_tfc =
        MakeTexFetchConst2D(yuy2_phys, 1280U, 720U, TextureFormat::k_Cr_Y1_Cb_Y0_REP,
                            Endian::k8in32, /*tiled=*/false, /*pitch_tiles=*/40U);
    const TextureFetchConstant bink_y_tfc =
        MakeTexFetchConst2D(y_phys, 1280U, 720U, TextureFormat::k_8, Endian::kNone, /*tiled=*/false,
                            /*pitch_tiles=*/40U);
    const TextureFetchConstant bink_c_tfc =
        MakeTexFetchConst2D(c_phys, 640U, 360U, TextureFormat::k_8, Endian::kNone, /*tiled=*/false,
                            /*pitch_tiles=*/24U);

    (void)k_bink_yuy2_bytes;
    (void)k_bink_y_bytes;
    (void)k_bink_c_bytes;

    for (const auto& bink_tfc : {bink_yuy2_tfc, bink_y_tfc, bink_c_tfc}) {
      const TextureResolveResult bres = tc.ResolveTexture(bink_tfc, &bt, cur_fence);
      REQUIRE(bres.ok);
      REQUIRE(bres.uploaded_or_updated);
      REQUIRE(bres.texture_resource_id != 0U);
      REQUIRE(bres.texture_resource_id != fallback_view_id);
      REQUIRE(tc.ResidentBytes() <= tc.MaxCacheBytes());
    }

    // 2. Stream 50 unique world/character/UI textures in this frame.
    for (std::uint32_t u = 0U; u < k_unique_per_frame; ++u, ++tex_cursor) {
      TextureFetchConstant tfc{};
      if (tex_cursor < 4150U) {
        const std::uint32_t phys = k_small_stream_base + (tex_cursor * 0x1000U);
        auto* p = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(phys));
        p[0] = 0xFF000000U | tex_cursor;
        tfc = MakeTexFetchConst2D(phys, 32U, 32U, TextureFormat::k_8_8_8_8, Endian::k8in32,
                                  /*tiled=*/true);
      } else {
        const std::uint32_t large_idx = tex_cursor - 4150U;
        const std::uint32_t phys = k_large_stream_base + (large_idx * k_large_stream_stride);
        auto* p = reinterpret_cast<std::uint32_t*>(memory.TranslatePhysical(phys));
        p[0] = 0xAA550000U | large_idx;
        tfc = MakeTexFetchConst2D(phys, 512U, 256U, TextureFormat::k_8_8_8_8, Endian::k8in32,
                                  /*tiled=*/true);
      }

      const TextureResolveResult res = tc.ResolveTexture(tfc, &bt, cur_fence);
      REQUIRE(res.ok);
      REQUIRE(res.texture_resource_id != 0U);
      REQUIRE(res.texture_resource_id != fallback_view_id);
      REQUIRE(tc.ResidentBytes() <= tc.MaxCacheBytes());
      REQUIRE(tc.Stats().cached_texture_count <= tc.MaxCachedTextures());
      peak_cached_textures = std::max(peak_cached_textures, tc.Stats().cached_texture_count);
    }

    bt.EndCommandBuffer();
    const std::uint64_t committed = ctx.EndAndCommitFrame();
    REQUIRE(committed > 0U);
  }

  CHECK(tex_cursor == k_total_unique_textures);
  CHECK(peak_cached_textures > 1024U);
  CHECK(peak_cached_textures <= 4096U);
  CHECK(tc.ResidentBytes() <= tc.MaxCacheBytes());

  const TextureCacheStats soak_stats = tc.Stats();
  CHECK(soak_stats.cache_misses == k_total_unique_textures + (k_bink_ring_slots * 3U));
  CHECK(soak_stats.dirty_reuploads == (k_frames - k_bink_ring_slots) * 3U);
  CHECK(soak_stats.lru_evictions > 400U);

  // Wait for all triple-buffered frames to retire and verify zero leaked retirements or view slots.
  ctx.WaitForIdle(5000U);
  (void)ctx.DrainCompletedRetirements();

  const Metal4ContextStats drained_ctx_stats = ctx.Stats();
  CHECK(ctx.PendingRetirementCount() == 0U);
  CHECK(drained_ctx_stats.pending_deferred_retirements == 0U);
  CHECK(drained_ctx_stats.active_persistent_view_slots == tc.Stats().cached_texture_count);
  CHECK(drained_ctx_stats.active_persistent_view_slots +
            drained_ctx_stats.free_persistent_view_slots ==
        ctx.PersistentViewSlotCapacity());

  // Clear all cached textures and verify MTLResidencySet & view pool return to exact baseline.
  tc.ClearAll();
  ctx.WaitForIdle(5000U);
  (void)ctx.DrainCompletedRetirements();

  CHECK(tc.ResidentBytes() == 0U);
  CHECK(tc.Stats().cached_texture_count == 0U);
  CHECK(ctx.Stats().active_persistent_view_slots == 0U);
  CHECK(ctx.Stats().free_persistent_view_slots == ctx.PersistentViewSlotCapacity());
  CHECK(ctx.Stats().pending_deferred_retirements == 0U);
  CHECK(ctx.ResidencySetAllocationCount() == baseline_residency);

  tc.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 9 EdramManager max_private_resident_bytes LRU eviction, zero mid-frame eviction "
          "& staging trim",
          "[gpu][metal4][sprint9]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  xello::memory::Memory memory;
  REQUIRE(memory.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&memory));
  const std::uint64_t baseline_residency = ctx.ResidencySetAllocationCount();

  EdramManager em;
  EdramManagerConfig cfg{};
  cfg.max_cached_surfaces = 64U;
  cfg.max_private_resident_bytes = 64ULL * k_mib;
  REQUIRE(em.Initialize(&ctx, &memory, cfg));

  // 1. Zero mid-frame eviction check: inside ONE uncommitted frame, prepare 4 distinct 2x-scale
  //    (2560x1440) RGBA16Float + Depth32Float_Stencil8 persistent passes exceeding 64 MiB. None of
  //    the uncommitted in-flight targets may be evicted mid-frame!
  REQUIRE(ctx.BeginFrame());
  for (std::uint32_t pass = 0U; pass < 4U; ++pass) {
    EdramRenderPassRequest req{};
    req.width = 2560U;
    req.height = 1440U;
    req.msaa_samples = MsaaSamples::k1X;
    req.transient_color = false;
    req.transient_depth = false;
    req.enable_depth_stencil = true;
    req.force_tier_a = true;
    req.clear_color[0] = true;
    req.clear_depth = true;
    req.clear_stencil = true;
    req.pass_desc.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = pass * 512U,
        .pitch_pixels = 2560U,
        .height_pixels = 1440U,
        .msaa_samples = MsaaSamples::k1X,
        .color_format = ColorRenderTargetFormat::k_16_16_16_16_FLOAT,
    };
    req.pass_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = 256U + (pass * 512U),
        .pitch_pixels = 2560U,
        .height_pixels = 1440U,
        .msaa_samples = MsaaSamples::k1X,
        .depth_format = DepthRenderTargetFormat::kD24FS8,
    };
    REQUIRE(em.PrepareRenderPass(req));
    CHECK(em.HasActiveColorAttachment(0U));
    CHECK(em.HasActiveDepthAttachment());
    CHECK(em.Stats().surface_evictions == 0U);
  }
  CHECK(em.PrivateResidentBytes() > cfg.max_private_resident_bytes);
  REQUIRE(ctx.EndAndCommitFrame() > 0U);

  // 2. Multi-frame byte-budget LRU eviction across varying edram_base, 1x/2x/4x MSAA, and
  //    2x-scale render targets: retired surfaces from earlier frames must be evicted so
  //    private_resident_bytes <= max_private_resident_bytes (64 MiB) on every frame!
  struct PassVariant {
    std::uint32_t width;
    std::uint32_t height;
    MsaaSamples msaa;
    ColorRenderTargetFormat color_fmt;
    std::uint32_t color_base;
    std::uint32_t depth_base;
  };
  const std::array<PassVariant, 12U> variants = {{
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_8_8_8_8,
       .color_base = 0U,
       .depth_base = 640U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k2X,
       .color_fmt = ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
       .color_base = 128U,
       .depth_base = 768U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k4X,
       .color_fmt = ColorRenderTargetFormat::k_8_8_8_8,
       .color_base = 256U,
       .depth_base = 1024U},
      {.width = 2560U,
       .height = 1440U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_8_8_8_8,
       .color_base = 384U,
       .depth_base = 1152U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k2X,
       .color_fmt = ColorRenderTargetFormat::k_16_16_16_16_FLOAT,
       .color_base = 512U,
       .depth_base = 1280U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_2_10_10_10,
       .color_base = 640U,
       .depth_base = 1408U},
      {.width = 2560U,
       .height = 1440U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_2_10_10_10,
       .color_base = 768U,
       .depth_base = 1536U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k4X,
       .color_fmt = ColorRenderTargetFormat::k_2_10_10_10,
       .color_base = 896U,
       .depth_base = 1664U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_16_16_16_16,
       .color_base = 1024U,
       .depth_base = 1792U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k2X,
       .color_fmt = ColorRenderTargetFormat::k_8_8_8_8_GAMMA,
       .color_base = 1152U,
       .depth_base = 1920U},
      {.width = 2560U,
       .height = 1440U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_8_8_8_8,
       .color_base = 1280U,
       .depth_base = 128U},
      {.width = 1280U,
       .height = 720U,
       .msaa = MsaaSamples::k1X,
       .color_fmt = ColorRenderTargetFormat::k_32_32_FLOAT,
       .color_base = 1408U,
       .depth_base = 256U},
  }};

  for (const auto& v : variants) {
    REQUIRE(ctx.BeginFrame());
    EdramRenderPassRequest req{};
    req.width = v.width;
    req.height = v.height;
    req.msaa_samples = v.msaa;
    req.transient_color = false;
    req.transient_depth = false;
    req.enable_depth_stencil = true;
    req.force_tier_a = true;
    req.clear_color[0] = true;
    req.clear_depth = true;
    req.clear_stencil = true;
    req.pass_desc.color_targets[0] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = v.color_base,
        .pitch_pixels = v.width,
        .height_pixels = v.height,
        .msaa_samples = v.msaa,
        .color_format = v.color_fmt,
    };
    req.pass_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = v.depth_base,
        .pitch_pixels = v.width,
        .height_pixels = v.height,
        .msaa_samples = v.msaa,
        .depth_format = DepthRenderTargetFormat::kD24FS8,
    };
    REQUIRE(em.PrepareRenderPass(req));
    REQUIRE(em.HasActiveColorAttachment(0U));
    REQUIRE(em.HasActiveDepthAttachment());
    CHECK(em.PrivateResidentBytes() <= cfg.max_private_resident_bytes);
    CHECK(em.Stats().private_resident_bytes <= cfg.max_private_resident_bytes);
    REQUIRE(ctx.EndAndCommitFrame() > 0U);
  }

  CHECK(em.Stats().surface_evictions > 0U);
  CHECK(em.PrivateResidentBytes() <= cfg.max_private_resident_bytes);

  // 3. Oversized (> 32 MiB) depth/stencil staging buffer idle trim after 120 unused frames.
  Metal4BarrierTracker bt;
  REQUIRE(ctx.BeginFrame());
  bt.BeginCommandBuffer();
  EdramDepthTransferRequest upload_req{};
  upload_req.edram_base = 0U;
  upload_req.guest_base_bytes = 0x02000000U;
  upload_req.guest_pitch_pixels = 3072U;
  upload_req.rect_width = 3072U;
  upload_req.rect_height = 2560U;  // 3072 * 2560 * 5 B = 39.3 MiB > 32 MiB
  upload_req.msaa_samples = MsaaSamples::k1X;
  upload_req.depth_format = DepthRenderTargetFormat::kD24FS8;
  upload_req.endian = Endian::k8in32;
  upload_req.guest_tiled = true;
  upload_req.include_stencil = true;
  REQUIRE(em.UploadDepthFromGuestRam(upload_req, 3072U, 2560U, &bt));
  CHECK(em.StagingBufferBytes() > 32ULL * k_mib);
  bt.EndCommandBuffer();
  REQUIRE(ctx.EndAndCommitFrame() > 0U);

  for (std::uint32_t f = 0U; f < 120U; ++f) {
    REQUIRE(ctx.BeginFrame());
    EdramRenderPassRequest idle_req{};
    idle_req.width = 1280U;
    idle_req.height = 720U;
    idle_req.msaa_samples = MsaaSamples::k1X;
    idle_req.transient_color = true;
    idle_req.transient_depth = true;
    idle_req.force_tier_a = true;
    REQUIRE(em.PrepareRenderPass(idle_req));
    if (f < 119U) {
      CHECK(em.StagingBufferBytes() > 32ULL * k_mib);
    }
    REQUIRE(ctx.EndAndCommitFrame() > 0U);
  }

  CHECK(em.StagingBufferBytes() == 0U);
  CHECK(em.Stats().staging_trims >= 1U);

  em.Shutdown();
  ctx.WaitForIdle(5000U);
  (void)ctx.DrainCompletedRetirements();
  CHECK(ctx.PendingRetirementCount() == 0U);
  CHECK(ctx.Stats().pending_deferred_retirements == 0U);
  CHECK(ctx.ResidencySetAllocationCount() == baseline_residency);

  ctx.Shutdown();
}

}  // namespace xello::gpu::metal4
