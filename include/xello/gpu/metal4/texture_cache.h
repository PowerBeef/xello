// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::gpu::metal4 {

class Metal4Context;

// Registers GPU texture cache CVars in CVarRegistry::Instance() (idempotent):
//   - gpu.texture_cache_budget_mib (uint64_t, default 1536 -> 1.5 GiB, clamped [64, 8192] MiB)
//   - gpu.clear_memory_page_state  (bool, default false)
void RegisterTextureCacheCVars();

// Returns the effective CVar-configured resident GPU texture cache budget in bytes
// (clamped to [64 MiB, 8192 MiB], defaulting to 1536 MiB).
[[nodiscard]] std::uint64_t GetConfiguredTextureCacheBudgetBytes() noexcept;

// Configuration for the GPU compute TextureCache.
struct TextureCacheConfig {
  // Hard resident GPU cache cap (default 1.5 GiB within Apple Silicon 16 GiB UMA budget).
  std::uint64_t max_cache_bytes = 1536ULL * 1024ULL * 1024ULL;
  // Maximum concurrent cached texture entries (bounded by persistent MTLTextureViewPool slots).
  std::uint32_t max_cached_textures = 4096U;
  // Optional override for CVar `gpu.clear_memory_page_state` (false = use CRC32 skip optimization).
  bool clear_memory_page_state = false;
  // Reconstruct normal-map Z channel in CTX1 decode when requested by profile/tests.
  bool ctx1_reconstruct_z = false;
};

// Telemetry counters for TextureCache performance, dirty-table CRC32 validation, and LRU eviction.
struct TextureCacheStats {
  std::uint64_t cache_hits = 0U;
  std::uint64_t cache_misses = 0U;
  std::uint64_t crc_validated_skips = 0U;
  std::uint64_t gpu_write_invalidations = 0U;
  std::uint64_t dirty_reuploads = 0U;
  std::uint64_t dirty_pages_consumed = 0U;
  std::uint64_t crc32_bytes_hashed = 0U;
  std::uint64_t lru_evictions = 0U;
  std::uint64_t compute_untile_dispatches = 0U;
  std::uint64_t bc_blit_uploads = 0U;
  std::uint64_t ctx1_decodes = 0U;
  std::uint64_t dxt3a_decodes = 0U;
  std::uint64_t cached_texture_count = 0U;
  std::uint64_t sampler_cache_count = 0U;
  std::uint64_t resident_bytes = 0U;
  std::uint64_t staging_buffer_bytes = 0U;
  std::uint64_t staging_trims = 0U;
  std::uint64_t validate_calls = 0U;
  double total_validate_ms = 0.0;
  double avg_validate_us = 0.0;

  [[nodiscard]] constexpr bool operator==(const TextureCacheStats&) const noexcept = default;
};

// Pure C++23 lookup result returned when resolving a Xenos TextureFetchConstant.
struct TextureResolveResult {
  bool ok = false;
  bool cache_hit = false;
  bool uploaded_or_updated = false;
  bool crc_skipped = false;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint32_t depth = 1U;
  std::uint32_t mip_levels = 1U;
  float applied_min_lod = 0.0F;
  float applied_max_lod = 15.0F;
  std::uint64_t texture_resource_id = 0U;
  std::uint64_t sampler_resource_id = 0U;
  bool is_2d_array = false;
  std::uint32_t host_pixel_format = 0U;
};

// GPU Compute Texture Cache & Deswizzling Engine:
// - Untiles Xenos 2D (32x32) and 3D (32x16x4) macro-tiled textures directly from zero-copy
//   guestRAMBuffer inside unified MTL4ComputeCommandEncoder into MTLStorageModePrivate +
//   MTLTextureCompressionTypeLossless textures.
// - Supports native Apple Silicon BC1-BC5 (DXT5A->BC4, DXN->BC5 + MTLTextureSwizzleChannels),
//   Xenos-exclusive CTX1 / DXT3A / DXT3A_AS_1_1_1_1 compute decoders, and uncompressed
//   1D/2D/3D/Cube.
// - Stamps lightweight views into MTLTextureViewPool using Metal 4.1
// MTLTextureViewDescriptor.minLOD
//   (zero mip-chain copies) and caches 16-slot MTLSamplerState descriptors from Xenos fetch words.
// - Invalidates textures via Phase 1's 128 KiB 4 KiB dirty byte table (SWPALB 0->1 + per-page write
//   epoch tracking) + ARM64 FEAT_CRC32 content digests (zero SIGSEGV faults, < 0.5 ms/frame).
// Pure C++23 PIMPL header: zero Metal/Obj-C types leak to C++ callers.
class TextureCache {
 public:
  struct Impl;

  TextureCache();
  ~TextureCache();

  TextureCache(const TextureCache&) = delete;
  TextureCache& operator=(const TextureCache&) = delete;
  TextureCache(TextureCache&&) = delete;
  TextureCache& operator=(TextureCache&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context* context, xello::memory::Memory* memory,
                                const TextureCacheConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;

  // Checks if `tfc` is already cached and clean (no dirty/mutated guest pages). When false, the
  // caller should ensure a compute encoder is open before calling ResolveTexture().
  [[nodiscard]] bool NeedsComputeUpload(const TextureFetchConstant& tfc);

  // Records that an asynchronous GPU write (eDRAM color/depth resolve, ROV resolve, or MEMEXPORT)
  // modified guest physical memory in [phys_addr, phys_addr + byte_len). Cached textures
  // overlapping these 4 KiB pages bypass CPU FEAT_CRC32 skip (which would race or observe stale
  // pre-resolve guest RAM) and are re-untiled on the GPU timeline.
  void MarkGpuWrittenRange(std::uint32_t phys_addr, std::uint32_t byte_len) noexcept;

  // Resolves `tfc` to a GPU texture view (with minLOD + swizzle) and sampler resource ID.
  // If an upload/re-untile is required, opens a unified MTL4ComputeCommandEncoder on the active
  // MTL4CommandBuffer, dispatches GPU untile/decode kernels, records barrier state, and ends the
  // compute encoder. Caller must NOT have an active MTL4RenderCommandEncoder open when uploading.
  [[nodiscard]] TextureResolveResult ResolveTexture(const TextureFetchConstant& tfc,
                                                    Metal4BarrierTracker* barrier_tracker,
                                                    std::uint64_t current_fence = 0U);

  // Evicts least-recently-used textures to enforce `max_cache_bytes` (<= 1.5 GiB default).
  std::size_t EvictToBudget(std::uint64_t target_bytes);

  // Clears all cached textures (waits for GPU idle first).
  void ClearAll();

  // Controls CVar `gpu.clear_memory_page_state` behavior dynamically.
  void SetClearMemoryPageState(bool enabled) noexcept;
  [[nodiscard]] bool ClearMemoryPageState() const noexcept;

  [[nodiscard]] std::uint64_t MaxCacheBytes() const noexcept;
  [[nodiscard]] std::uint32_t MaxCachedTextures() const noexcept;
  [[nodiscard]] std::uint64_t ResidentBytes() const noexcept;
  [[nodiscard]] std::size_t StagingBufferBytes() const noexcept;
  [[nodiscard]] TextureCacheStats Stats() const noexcept;
  void ResetStats() noexcept;

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace xello::gpu::metal4
