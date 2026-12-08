// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "metal4_gs_internal.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xello::gpu::metal4 {

namespace {

[[nodiscard]] MTLPrimitiveType MapPrimitiveType(PrimitiveType type, bool* supported) noexcept {
  *supported = true;
  switch (type) {
    case PrimitiveType::kPointList:
      return MTLPrimitiveTypePoint;
    case PrimitiveType::kLineList:
      return MTLPrimitiveTypeLine;
    case PrimitiveType::kLineStrip:
    case PrimitiveType::k2DLineStrip:
      return MTLPrimitiveTypeLineStrip;
    case PrimitiveType::kTriangleList:
    case PrimitiveType::kTriangleWithWFlags:
      return MTLPrimitiveTypeTriangle;
    case PrimitiveType::kTriangleStrip:
    case PrimitiveType::k2DTriStrip:
      return MTLPrimitiveTypeTriangleStrip;
    default:
      *supported = false;
      return MTLPrimitiveTypeTriangle;
  }
}

[[nodiscard]] constexpr bool IsFaceCullableTopology(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kTriangleList:
    case PrimitiveType::kTriangleFan:
    case PrimitiveType::kTriangleStrip:
    case PrimitiveType::kTriangleWithWFlags:
    case PrimitiveType::k2DTriStrip:
    case PrimitiveType::kQuadList:
    case PrimitiveType::kQuadStrip:
    case PrimitiveType::kPolygon:
    case PrimitiveType::kTrianglePatch:
    case PrimitiveType::kQuadPatch:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] bool IsTessPatchPrimitive(PrimitiveType type) noexcept {
  return type == PrimitiveType::kTrianglePatch || type == PrimitiveType::kQuadPatch ||
         type == PrimitiveType::kLinePatch;
}

[[nodiscard]] bool IsRectOrQuadPrimitive(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kRectangleList:
    case PrimitiveType::k2DCopyRectListV0:
    case PrimitiveType::k2DCopyRectListV1:
    case PrimitiveType::k2DCopyRectListV2:
    case PrimitiveType::k2DCopyRectListV3:
    case PrimitiveType::k2DFillRectList:
    case PrimitiveType::kQuadList:
      return true;
    default:
      return false;
  }
}

}  // namespace

// Sprint #13 P0-GPU-01: Flush the active frame slot and cleanly restore render encoder, textures,
// PSO (re-validating rov_edram_mode / rasterization_enabled / depth_only_pass against the new
// pass), constant banks, dynamic state, and visibility mode after constant ring exhaustion.
bool Metal4GraphicsSystem::Impl::FlushAndRestoreOnDrawStateLocked(RegisterFile& regs,
                                                                  const DrawCallInfo& info,
                                                                  bool pure_vs_memexport,
                                                                  bool raster_enabled,
                                                                  EdramMode edram_mode) {
  constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
  (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
  if (!EnsureFrameActiveLocked()) {
    return false;
  }
  if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
    BindTexturesBeforeRenderPassLocked(regs);
  }
  const bool retry_encoder_ready =
      pure_vs_memexport ? EnsureAttachmentlessMemexportEncoderLocked()
                        : EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false,
                                                    FastClearRemapMode::kNone, &info);
  if (!retry_encoder_ready) {
    return false;
  }
  (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                  ResourceDomain::kGuestRam,
                                  GpuStage::kVertex | GpuStage::kFragment);
  if (argument_tables_dirty) {
    [active_render_encoder setArgumentTable:context.impl()->vertex_argument_table
                                   atStages:MTLRenderStageVertex];
    [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                   atStages:MTLRenderStageFragment];
    argument_tables_dirty = false;
  }

  const bool want_rov = raster_enabled && active_pass_is_rov;
  (void)edram_mode;
  const RenderPipelineKey retry_key = BuildRenderPipelineKeyLocked(regs, raster_enabled, want_rov);
  if (last_pipeline_handle == 0U || retry_key != last_pipeline_key) {
    const RenderPipelineLookupResult pso_res = pipeline_cache.GetOrCreateRenderPipeline(retry_key);
    if (!pso_res.ok) {
      return false;
    }
    last_pipeline_handle = pso_res.pipeline_handle;
    last_pipeline_key = retry_key;
    last_seen_spec_gen = pipeline_cache.SpecializationGeneration();
    pipeline_dirty = false;
  }

  regs.MarkAllDirty();
  const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
  if (active_vs_rgb_vfetch_count != 0U) {
    BindRgbVFetchTextureBuffersLocked(regs, &info);
  }
  if (!UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex)) {
    return false;
  }
  id<MTLRenderPipelineState> pso = LookupPipelineStateObject(pipeline_cache, last_pipeline_handle);
  if (pso == nil) {
    return false;
  }
  [active_render_encoder setRenderPipelineState:pso];
  last_bound_pso = pso;
  ApplyDynamicRenderStateLocked(regs, retry_dirty);
  state_force_rebind = false;
  SyncVisibilityResultModeLocked(regs);
  return true;
}

namespace {

// O(1) fence-aware LRU victim selection shared by ResolveCachedDmaIndexBufferLocked and headless
// unit tests. `lru` stores oldest at front() and MRU at back(); because last_used_fence is
// monotonically non-decreasing along `lru` in production, the very first entry is already the
// oldest completed entry (or oldest fallback victim if all entries are in-flight). A bounded
// 32-entry head probe also handles arbitrary non-monotonic test fences in strict O(1).
template <typename MapT, typename ListT>
[[nodiscard]] typename ListT::iterator SelectDmaIndexLruVictim(
    const MapT& cache, ListT& lru, std::uint64_t completed_fence) noexcept {
  constexpr std::size_t k_max_probe = 32U;
  std::size_t probed = 0U;
  for (auto lit = lru.begin(); lit != lru.end() && probed < k_max_probe; ++lit, ++probed) {
    const auto mit = cache.find(*lit);
    if (mit != cache.end() && mit->second.last_used_fence <= completed_fence) {
      return lit;
    }
  }
  return lru.begin();
}

}  // namespace

// Sprint #13 P0-GPU-01 / Sprint #15 Wave 1: Dirty-page-tracked byte-swapped DMA index buffer cache
// with 16,384-entry O(1) intrusive std::list LRU (zero warm heap allocations on cache hit!).
// Returns a resident GPU address valid for the active command buffer, or 0 if uncacheable
// (caller falls back to constant-ring staging with flush-and-retry).
std::uint64_t Metal4GraphicsSystem::Impl::ResolveCachedDmaIndexBufferLocked(
    const DrawCallInfo& info, bool is_u32, bool promote_u16_strip_to_u32, std::size_t out_bytes) {
  if (info.index_source != IndexSource::kDma || info.index_count == 0U || out_bytes == 0U ||
      memory == nullptr || !memory->IsInitialized() || context.impl() == nullptr ||
      context.impl()->device == nil) {
    return 0U;
  }
  const std::size_t aligned_out_bytes =
      xello::base::AlignUp(out_bytes, static_cast<std::size_t>(16U));
  if (aligned_out_bytes > k_dma_index_cache_max_bytes) {
    return 0U;
  }

  const std::uint32_t masked_phys =
      info.index_buffer_phys_addr & xello::memory::physical_address_mask;
  const std::size_t guest_elem_bytes = is_u32 ? 4U : 2U;
  const std::uint64_t guest_bytes_64 =
      static_cast<std::uint64_t>(info.index_count) * guest_elem_bytes;
  if (guest_bytes_64 == 0U ||
      static_cast<std::uint64_t>(masked_phys) >= xello::memory::physical_ram_size) {
    return 0U;
  }
  const std::uint32_t guest_bytes = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(guest_bytes_64, xello::memory::physical_ram_size - masked_phys));

  // Pitfall #28: 16-bit k8in32/k16in32 swaps halfwords across 32-bit word boundaries, so dirty
  // tracking & CRC32 hashing cover the enclosing 4-byte-aligned physical byte span.
  const std::uint32_t hash_start = masked_phys & ~3U;
  const std::uint64_t hash_end_64 = std::min<std::uint64_t>(
      xello::base::AlignUp(static_cast<std::uint64_t>(masked_phys) + guest_bytes, 4ULL),
      xello::memory::physical_ram_size);
  if (hash_end_64 <= hash_start) {
    return 0U;
  }
  const auto hash_len = static_cast<std::uint32_t>(hash_end_64 - hash_start);
  const std::uint32_t first_page = hash_start >> xello::memory::DirtyTracker::page_shift;
  const std::uint32_t last_page =
      (hash_start + hash_len - 1U) >> xello::memory::DirtyTracker::page_shift;

  if (index_page_epochs.size() != xello::memory::DirtyTracker::page_count) {
    index_page_epochs.assign(xello::memory::DirtyTracker::page_count, 0U);
  }

  // Consume DirtyConsumer::kIndexBufferCache bits BEFORE reading/hashing guest RAM (acq_rel).
  (void)memory->dirty_tracker().ConsumeDirtyPagesInRange(
      hash_start, hash_len, [&](std::uint32_t page) noexcept { ++index_page_epochs[page]; },
      xello::memory::DirtyConsumer::kIndexBufferCache);

  std::uint64_t epoch_sum = 0U;
  for (std::uint32_t p = first_page; p <= last_page; ++p) {
    epoch_sum += static_cast<std::uint64_t>(index_page_epochs[p]);
  }

  const DmaIndexCacheKey key{
      .phys_addr = masked_phys,
      .byte_size = guest_bytes,
      .index_type = static_cast<std::uint8_t>(info.index_format),
      .endian = static_cast<std::uint8_t>(info.index_endian),
      .promote_strip = static_cast<std::uint8_t>(promote_u16_strip_to_u32 ? 1U : 0U),
      .reserved = 0U,
  };

  const auto fill_swapped_indices = [&](void* dst_ptr) noexcept {
    const std::uint8_t* guest_ram_base = memory->physical_ram_backing_rw();
    if (promote_u16_strip_to_u32) {
      auto* dst = static_cast<std::uint32_t*>(dst_ptr);
      for (std::uint32_t i = 0U; i < info.index_count; ++i) {
        dst[i] = static_cast<std::uint32_t>(FetchGuestIndex16(
            guest_ram_base, xello::memory::physical_ram_size, masked_phys, i, info.index_endian));
      }
    } else if (is_u32) {
      auto* dst = static_cast<std::uint32_t*>(dst_ptr);
      for (std::uint32_t i = 0U; i < info.index_count; ++i) {
        dst[i] = FetchGuestIndex32(guest_ram_base, xello::memory::physical_ram_size, masked_phys, i,
                                   info.index_endian);
      }
    } else {
      auto* dst = static_cast<std::uint16_t*>(dst_ptr);
      for (std::uint32_t i = 0U; i < info.index_count; ++i) {
        dst[i] = FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size, masked_phys, i,
                                   info.index_endian);
      }
    }
  };

  const std::uint64_t cur_fence = context.NextCommitFenceValue();
  const auto it = dma_index_cache.find(key);
  if (it != dma_index_cache.end()) {
    DmaIndexCacheEntry& entry = it->second;
    if (entry.validated_epoch_sum == epoch_sum) {
      entry.last_used_fence = cur_fence;
      entry.lru_seq = ++index_cache_lru_seq;
      dma_index_lru.splice(dma_index_lru.end(), dma_index_lru, entry.lru_it);
      index_cache_hits.fetch_add(1U, std::memory_order_relaxed);
      return entry.gpu_address;
    }

    const std::uint32_t new_crc = xello::memory::DirtyTracker::HashBytes(
        memory->physical_ram_backing_rw() + hash_start, hash_len);
    entry.validated_epoch_sum = epoch_sum;
    if (new_crc == entry.content_crc32) {
      // False sharing on a 4 KiB physical page: exact index bytes unchanged.
      entry.last_used_fence = cur_fence;
      entry.lru_seq = ++index_cache_lru_seq;
      dma_index_lru.splice(dma_index_lru.end(), dma_index_lru, entry.lru_it);
      index_cache_hits.fetch_add(1U, std::memory_order_relaxed);
      return entry.gpu_address;
    }

    // Actual index data mutation: avoid overwriting a buffer still referenced by in-flight GPU.
    const std::uint64_t completed_fence = context.CompletedFenceValue();
    if (entry.buffer == nil || entry.alloc_bytes < aligned_out_bytes ||
        entry.last_used_fence > completed_fence) {
      if (entry.buffer != nil) {
        context.impl()->RetireAllocation(entry.buffer, entry.last_used_fence);
        dma_index_cache_bytes = (dma_index_cache_bytes >= entry.alloc_bytes)
                                    ? (dma_index_cache_bytes - entry.alloc_bytes)
                                    : 0U;
        entry.buffer = nil;
        entry.gpu_address = 0U;
        entry.alloc_bytes = 0U;
      }
      @autoreleasepool {
        const MTLResourceOptions opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> new_buf = [context.impl()->device newBufferWithLength:aligned_out_bytes
                                                                    options:opts];
        if (new_buf == nil) {
          dma_index_lru.erase(entry.lru_it);
          dma_index_cache.erase(it);
          return 0U;
        }
        new_buf.label = @"Xello-DmaIndexCacheBuffer";
        (void)context.impl()->AddResidentAllocation(new_buf);
        entry.buffer = new_buf;
        entry.gpu_address = static_cast<std::uint64_t>(new_buf.gpuAddress);
        entry.alloc_bytes = aligned_out_bytes;
        dma_index_cache_bytes += aligned_out_bytes;
      }
    }
    fill_swapped_indices([entry.buffer contents]);
    entry.content_crc32 = new_crc;
    entry.last_used_fence = cur_fence;
    entry.lru_seq = ++index_cache_lru_seq;
    dma_index_lru.splice(dma_index_lru.end(), dma_index_lru, entry.lru_it);
    index_cache_misses.fetch_add(1U, std::memory_order_relaxed);
    return entry.gpu_address;
  }

  // Cache miss: enforce 64 MiB / 16,384-entry O(1) LRU cap before allocating.
  const std::uint64_t completed_fence = context.CompletedFenceValue();
  while (!dma_index_lru.empty() &&
         (dma_index_cache_bytes + aligned_out_bytes > k_dma_index_cache_max_bytes ||
          dma_index_cache.size() >= k_dma_index_cache_max_entries)) {
    const auto victim_lru_it =
        SelectDmaIndexLruVictim(dma_index_cache, dma_index_lru, completed_fence);
    const auto victim = dma_index_cache.find(*victim_lru_it);
    dma_index_lru.erase(victim_lru_it);
    if (victim == dma_index_cache.end()) {
      continue;
    }
    if (victim->second.buffer != nil) {
      context.impl()->RetireAllocation(victim->second.buffer, victim->second.last_used_fence);
    }
    dma_index_cache_bytes = (dma_index_cache_bytes >= victim->second.alloc_bytes)
                                ? (dma_index_cache_bytes - victim->second.alloc_bytes)
                                : 0U;
    dma_index_cache.erase(victim);
  }

  if (dma_index_cache.empty()) {
    dma_index_cache.reserve(2048U);
  }

  id<MTLBuffer> buf = nil;
  @autoreleasepool {
    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    buf = [context.impl()->device newBufferWithLength:aligned_out_bytes options:opts];
    if (buf == nil) {
      return 0U;
    }
    buf.label = @"Xello-DmaIndexCacheBuffer";
    (void)context.impl()->AddResidentAllocation(buf);
  }

  const std::uint32_t crc = xello::memory::DirtyTracker::HashBytes(
      memory->physical_ram_backing_rw() + hash_start, hash_len);
  fill_swapped_indices([buf contents]);

  dma_index_lru.push_back(key);
  DmaIndexCacheEntry entry{};
  entry.buffer = buf;
  entry.gpu_address = static_cast<std::uint64_t>(buf.gpuAddress);
  entry.alloc_bytes = aligned_out_bytes;
  entry.first_page = first_page;
  entry.last_page = last_page;
  entry.hash_start = hash_start;
  entry.hash_len = hash_len;
  entry.validated_epoch_sum = epoch_sum;
  entry.content_crc32 = crc;
  entry.last_used_fence = cur_fence;
  entry.lru_seq = ++index_cache_lru_seq;
  entry.lru_it = std::prev(dma_index_lru.end());

  const std::uint64_t gpu_addr = entry.gpu_address;
  dma_index_cache.emplace(key, std::move(entry));
  dma_index_cache_bytes += aligned_out_bytes;
  index_cache_misses.fetch_add(1U, std::memory_order_relaxed);
  return gpu_addr;
}

void Metal4GraphicsSystem::Impl::ClearDmaIndexCacheLocked() {
  if (context.impl() != nullptr) {
    for (auto& [k, entry] : dma_index_cache) {
      if (entry.buffer != nil) {
        context.impl()->RetireAllocation(entry.buffer, entry.last_used_fence);
        entry.buffer = nil;
      }
    }
  }
  dma_index_cache.clear();
  dma_index_lru.clear();
  dma_index_cache_bytes = 0U;
  index_cache_lru_seq = 0U;
  index_page_epochs.clear();
}

namespace testing {

// Headless CPU-runnable test hook verifying Metal4GraphicsSystem::Impl's exact 16,384-entry
// k_dma_index_cache_max_entries constant, 64 MiB byte cap, zero-alloc splice-on-hit, and O(1)
// fence-aware SelectDmaIndexLruVictim eviction order.
struct DmaIndexLruVerifyResult {
  std::size_t max_entries = 0U;
  std::size_t max_bytes = 0U;
  std::size_t final_entries = 0U;
  std::size_t evictions = 0U;
  std::uint32_t first_evicted_phys = 0U;
  std::uint32_t second_evicted_phys = 0U;
  bool touched_entry_survived = false;
  bool inflight_skipped_for_completed = false;
};

DmaIndexLruVerifyResult VerifyDmaIndexLruPolicyForTest() {
  using Key = Metal4GraphicsSystem::Impl::DmaIndexCacheKey;
  using KeyHash = Metal4GraphicsSystem::Impl::DmaIndexCacheKeyHash;
  struct SimEntry {
    std::uint64_t last_used_fence = 0U;
    std::list<Key>::iterator lru_it{};
  };

  DmaIndexLruVerifyResult out{};
  out.max_entries = Metal4GraphicsSystem::Impl::k_dma_index_cache_max_entries;
  out.max_bytes = Metal4GraphicsSystem::Impl::k_dma_index_cache_max_bytes;

  std::unordered_map<Key, SimEntry, KeyHash> cache;
  std::list<Key> lru;
  cache.reserve(out.max_entries);

  const auto make_key = [](std::uint32_t idx) noexcept -> Key {
    return Key{
        .phys_addr = 0x01000000U + idx * 64U,
        .byte_size = 64U,
        .index_type = 0U,
        .endian = 1U,
        .promote_strip = 0U,
        .reserved = 0U,
    };
  };

  // Fill to exact k_dma_index_cache_max_entries (16,384): 0 evictions.
  for (std::uint32_t i = 0U; i < out.max_entries; ++i) {
    const Key k = make_key(i);
    lru.push_back(k);
    // Mark entry 0 as in-flight (fence=20), entry 1 as completed (fence=5), entry 2+ as fence=10.
    const std::uint64_t f = (i == 0U) ? 20U : ((i == 1U) ? 5U : 10U);
    cache.emplace(k, SimEntry{.last_used_fence = f, .lru_it = std::prev(lru.end())});
  }

  // Touch entry 2 (promote to MRU via zero-alloc O(1) splice).
  const Key touched_key = make_key(2U);
  {
    auto it = cache.find(touched_key);
    if (it != cache.end()) {
      it->second.last_used_fence = 25U;
      lru.splice(lru.end(), lru, it->second.lru_it);
    }
  }

  // Insert 2 more entries with completed_fence = 12:
  // - Eviction #1 must skip in-flight entry 0 (fence=20 > 12) and evict entry 1 (fence=5 <= 12)!
  // - Eviction #2 must skip entry 0 (fence=20 > 12), skip touched entry 2 (now at MRU), and
  //   evict entry 3 (fence=10 <= 12)!
  for (std::uint32_t extra = 0U; extra < 2U; ++extra) {
    const auto victim_lru_it = SelectDmaIndexLruVictim(cache, lru, /*completed_fence=*/12U);
    const std::uint32_t evicted_phys = victim_lru_it->phys_addr;
    if (extra == 0U) {
      out.first_evicted_phys = evicted_phys;
    } else {
      out.second_evicted_phys = evicted_phys;
    }
    cache.erase(*victim_lru_it);
    lru.erase(victim_lru_it);
    ++out.evictions;

    const Key nk = make_key(static_cast<std::uint32_t>(out.max_entries + extra));
    lru.push_back(nk);
    cache.emplace(nk, SimEntry{.last_used_fence = 26U + extra, .lru_it = std::prev(lru.end())});
  }

  out.final_entries = cache.size();
  out.touched_entry_survived = cache.contains(touched_key);
  out.inflight_skipped_for_completed = cache.contains(make_key(0U)) &&
                                       (out.first_evicted_phys == make_key(1U).phys_addr) &&
                                       (out.second_evicted_phys == make_key(3U).phys_addr);
  return out;
}

}  // namespace testing

// D3D9-GAP-07: Executes the guest's translated VS (`xenos_vs_mesh_main`) and guest's translated
// PS (`active_ps_hash`) on an MTL4MeshRenderPipelineDescriptor for kRectangleList, kQuadList,
// and sized kPointList draws (preserving all 16 interpolators, arbitrary vfetch strides,
// textures, alpha test, stencil, blend state, IndexSource::kImmediate, and Tier-B ROV!).
bool Metal4GraphicsSystem::Impl::TryDispatchGuestMeshDrawLocked(
    const DrawCallInfo& info, RegisterFile& regs, bool is_quad, bool is_point,
    const std::array<float, 2U>& pt_size, bool reset_enabled, std::uint32_t reset_index) {
  if (active_vs_hash == 0U || active_ps_hash == 0U || active_vs_uses_memexport ||
      active_ps_uses_memexport) {
    return false;
  }

  const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
  if (edram_mode == EdramMode::kNop) {
    return false;
  }

  if (is_quad && regs.pa_su_sc_mode_cntl().cull_mode() == CullMode::kFrontAndBack) {
    front_and_back_culled_draws.fetch_add(1U, std::memory_order_relaxed);
    return true;
  }

  // Pure no-op draw (all color write masks zero, depth/stencil inactive, no memexport/queries):
  // skip opening a render pass so D3D9 init / inter-pass dummy draws never poison eDRAM tiles.
  if (regs.rb_color_mask().raw == 0U && !IsDepthStencilActive(regs) && !viz_query_active &&
      !zpd_counting_active) {
    return true;
  }

  const std::uint32_t verts_per_prim = is_point ? 1U : (is_quad ? 4U : 3U);
  const std::uint32_t prim_count = info.index_count / verts_per_prim;
  if (prim_count == 0U) {
    return true;
  }

  // Xbox 360 D3DDevice::Clear writes a 1x (80x16 px/tile) or 2x (80x8 px/tile) render target
  // using a half-pitch 4x-MSAA (40x8 px/tile) kRectangleList draw. In auto/tier_a modes, remap
  // onto the underlying 1x (2x X, 2x Y) or 2x (2x X, 1x Y) target so Tier-A clears stay coherent
  // with subsequent draws without triggering spurious MSAA-mismatch ROV escalations; in forced
  // tier_b mode, execute raw 4x bit-exact eDRAM tiling directly.
  std::uint32_t vfetch0_stride_dwords = 0U;
  std::uint32_t vfetch0_offset_dwords = 0U;
  if (active_vs_vfetch0_layout.valid && active_vs_vfetch0_layout.fetch_slot == 0U) {
    vfetch0_stride_dwords = active_vs_vfetch0_layout.stride_dwords;
    vfetch0_offset_dwords = active_vs_vfetch0_layout.offset_dwords;
  } else {
    for (std::uint32_t bi = 0U; bi < active_vs_rgb_vfetch_count; ++bi) {
      if (active_vs_rgb_vfetch_bindings[bi].fetch_slot == 0U &&
          active_vs_rgb_vfetch_bindings[bi].stride_dwords >= 2U) {
        vfetch0_stride_dwords = active_vs_rgb_vfetch_bindings[bi].stride_dwords;
        vfetch0_offset_dwords = active_vs_rgb_vfetch_bindings[bi].offset_dwords;
        break;
      }
    }
  }
  const EdramTileTracker* tile_tracker = &edram_manager.tier_policy().tile_tracker();
  const FastClearRemapMode fast_clear_remap =
      (!is_quad && !is_point && (GetFastEdramModeOverride() != EdramModeOverride::kTierB))
          ? DetectXenos4xMsaaFastClear(info, regs, edram_rt_width, edram_rt_height, memory,
                                       tile_tracker, vfetch0_stride_dwords, vfetch0_offset_dwords)
          : FastClearRemapMode::kNone;

  // Bind VS & PS textures BEFORE opening/continuing render pass (critical for fullscreen
  // post-FX).
  if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
    BindTexturesBeforeRenderPassLocked(regs);
  }
  if (active_vs_rgb_vfetch_count != 0U &&
      context.impl()->TransientViewSlotsRemaining() < active_vs_rgb_vfetch_count + 64U) {
    (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!EnsureFrameActiveLocked()) {
      return false;
    }
    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
  }

  if (active_render_encoder != nil &&
      barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                     GpuStage::kMesh | GpuStage::kFragment,
                                                     /*aliased_read=*/false)) {
    EndRenderEncoderLocked();
  }

  if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, fast_clear_remap, &info)) {
    return false;
  }

  RenderPipelineKey key =
      BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true, /*rov_mode=*/active_pass_is_rov,
                                   /*ps_point_sprite_coord_input=*/is_point);
  id<MTLRenderPipelineState> pso = nil;
  if (last_guest_mesh_pso != nil && key == last_guest_mesh_key) {
    pso = last_guest_mesh_pso;
  } else {
    const RenderPipelineLookupResult pso_res = pipeline_cache.GetOrCreateGuestMeshPipeline(key);
    if (!pso_res.ok) {
      return false;
    }
    pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
    if (pso == nil) {
      return false;
    }
    last_guest_mesh_key = key;
    last_guest_mesh_pso = pso;
  }

  const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

  if (active_vs_rgb_vfetch_count != 0U) {
    BindRgbVFetchTextureBuffersLocked(regs, &info);
  }

  const auto flush_and_restore_mesh_state = [&]() -> bool {
    constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
    (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!EnsureFrameActiveLocked()) {
      return false;
    }
    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
    if (active_render_encoder != nil &&
        barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                       GpuStage::kMesh | GpuStage::kFragment,
                                                       /*aliased_read=*/false)) {
      EndRenderEncoderLocked();
    }
    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, fast_clear_remap, &info)) {
      return false;
    }
    const RenderPipelineKey retry_key =
        BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true, /*rov_mode=*/active_pass_is_rov,
                                     /*ps_point_sprite_coord_input=*/is_point);
    if (retry_key != key) {
      key = retry_key;
      const RenderPipelineLookupResult pso_res = pipeline_cache.GetOrCreateGuestMeshPipeline(key);
      if (!pso_res.ok) {
        return false;
      }
      pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
      if (pso == nil) {
        return false;
      }
      last_guest_mesh_key = key;
      last_guest_mesh_pso = pso;
    }
    regs.MarkAllDirty();
    const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
    if (active_vs_rgb_vfetch_count != 0U) {
      BindRgbVFetchTextureBuffersLocked(regs, &info);
    }
    if (!UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex, fast_clear_remap)) {
      return false;
    }
    ApplyDynamicRenderStateLocked(regs, retry_dirty, fast_clear_remap);
    return true;
  };

  if (!UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex, fast_clear_remap)) {
    if (!flush_and_restore_mesh_state()) {
      constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "TryDispatchGuestMeshDrawLocked: constant ring exhausted after flush");
      // Restore dirty flags so OnDraw's fallback path rebinds full register state cleanly.
      regs.MarkAllDirty();
      return false;
    }
  } else {
    ApplyDynamicRenderStateLocked(regs, dirty_flags, fast_clear_remap);
  }

  const bool is_immediate = (info.index_source == IndexSource::kImmediate);
  const std::array<float, 2U> pt_minmax =
      DecodeXenosPointMinMaxRegister(regs.Read(Register::kPaSuPointMinMax));
  ucode::XelloMeshDrawParamsLayout mparams{};
  mparams.primitive_kind =
      is_point ? ucode::mesh_kind_point_list
               : (is_quad ? ucode::mesh_kind_quad_list : ucode::mesh_kind_rectangle_list);
  mparams.flags =
      (info.is_indexed() ? ucode::mesh_flag_indexed : 0U) |
      ((info.index_format == IndexFormat::kInt32) ? ucode::mesh_flag_index32 : 0U) |
      (reset_enabled ? ucode::mesh_flag_reset_enabled : 0U) |
      (is_immediate ? ucode::mesh_flag_immediate_indices : 0U) |
      (regs.pa_su_sc_mode_cntl().provoking_vtx_last() ? ucode::mesh_flag_provoking_vtx_last : 0U);
  mparams.index_base_bytes =
      is_immediate ? 0U : (info.index_buffer_phys_addr & xello::memory::physical_address_mask);
  mparams.index_endian = is_immediate ? static_cast<std::uint32_t>(Endian::kNone)
                                      : static_cast<std::uint32_t>(info.index_endian);
  mparams.index_count = info.index_count;
  mparams.primitive_count = prim_count;
  mparams.reset_index = reset_index;
  mparams.point_size_px = {(pt_size[0] > 0.0F) ? pt_size[0] : 1.0F,
                           (pt_size[1] > 0.0F) ? pt_size[1] : 1.0F};
  mparams.point_minmax_px = {(pt_minmax[0] > 0.0F) ? pt_minmax[0] : 0.0F,
                             (pt_minmax[1] >= mparams.point_minmax_px[0]) ? pt_minmax[1] : 4096.0F};
  mparams.viewport_size_px = {
      static_cast<float>(std::max(1.0, last_mtl_viewport.width)),
      static_cast<float>(std::max(1.0, last_mtl_viewport.height)),
  };

  std::uint64_t imm_indices_gpu_addr = (context.GuestRamGpuAddress() != 0U)
                                           ? context.GuestRamGpuAddress()
                                           : context.impl()->constant_ring_gpu_base;
  ConstantRingSlice mp_slice{};
  for (int attempt = 0; attempt < 2; ++attempt) {
    ConstantRingSlice imm_slice{};
    bool ok = true;
    if (is_immediate) {
      const bool is_u32 = (info.index_format == IndexFormat::kInt32);
      const std::size_t raw_bytes = static_cast<std::size_t>(info.index_count) * (is_u32 ? 4U : 2U);
      const std::size_t staged_bytes =
          xello::base::AlignUp(std::max<std::size_t>(raw_bytes, 4U), static_cast<std::size_t>(4U));
      imm_slice = context.AllocateConstants(staged_bytes, 16U);
      if (!imm_slice.valid()) {
        ok = false;
      }
    }
    if (ok) {
      mp_slice = context.AllocateConstants(sizeof(ucode::XelloMeshDrawParamsLayout), 256U);
      if (!mp_slice.valid()) {
        ok = false;
      }
    }
    if (ok) {
      if (is_immediate) {
        const bool is_u32 = (info.index_format == IndexFormat::kInt32);
        std::memset(imm_slice.cpu_ptr, 0, imm_slice.size_bytes);
        if (is_u32) {
          auto* dst = static_cast<std::uint32_t*>(imm_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            const std::uint32_t raw =
                (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
            dst[i] = GpuEndianSwap32(raw, info.index_endian);
          }
        } else {
          auto* dst = static_cast<std::uint16_t*>(imm_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            dst[i] = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
          }
        }
        imm_indices_gpu_addr = imm_slice.gpu_address;
        indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
      }
      std::memcpy(mp_slice.cpu_ptr, &mparams, sizeof(mparams));
      break;
    }
    if (attempt == 0 && flush_and_restore_mesh_state()) {
      continue;
    }
    constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "TryDispatchGuestMeshDrawLocked: constant ring exhausted for mesh params");
    regs.MarkAllDirty();
    return false;
  }

  (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                  ResourceDomain::kGuestRam, GpuStage::kMesh);

  id<MTL4ArgumentTable> mesh_tbl = context.impl()->vertex_argument_table;
  [mesh_tbl setAddress:mp_slice.gpu_address atIndex:ucode::mesh_draw_params_buffer_index];
  [mesh_tbl setAddress:imm_indices_gpu_addr atIndex:ucode::mesh_immediate_indices_buffer_index];

  SyncVisibilityResultModeLocked(regs);

  [active_render_encoder setRenderPipelineState:pso];
  if (is_point || !is_quad) {
    // Xbox 360 hardware ignores face culling for D3DPT_RECTLIST / 2D rects & point sprites.
    [active_render_encoder setCullMode:MTLCullModeNone];
  }
  [active_render_encoder setArgumentTable:mesh_tbl atStages:MTLRenderStageMesh];
  [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                 atStages:MTLRenderStageFragment];

  [active_render_encoder
             drawMeshThreadgroups:MTLSizeMake(prim_count, 1, 1)
      threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
        threadsPerMeshThreadgroup:MTLSizeMake(ucode::mesh_threads_per_threadgroup, 1, 1)];

  argument_tables_dirty = true;
  last_bound_pso = nil;
  pipeline_dirty = true;
  state_force_rebind = (is_point || !is_quad);
  if (active_pass_is_rov) {
    barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                /*resource_aliased=*/true);
  } else {
    barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    color_dirty_for_readback = true;
  }
  mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
  guest_mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
  if (!is_point) {
    converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
  }
  draws_executed.fetch_add(1U, std::memory_order_relaxed);
  frame_has_draws = true;
  RecordDrawForZpdLocked(regs);
  swapped_since_last_draw = false;
  return true;
}

// Sprint #11: Helper populating XelloTessDrawParamsLayout + optional staged immediate buffer for
// guest domain-shader tessellation (graphics MTL4MeshRenderPipelineDescriptor & compute
// memexport).
bool Metal4GraphicsSystem::Impl::BuildGuestTessDrawParamsLocked(
    const DrawCallInfo& info, TessellationMode tess_mode, float eff_min, float eff_max,
    std::uint32_t patch_count, ucode::XelloTessDrawParamsLayout* out_params,
    std::uint64_t* out_imm_gpu_addr) {
  const std::uint32_t patch_topo =
      (info.primitive_type == PrimitiveType::kQuadPatch)
          ? ucode::tess_topo_quad
          : ((info.primitive_type == PrimitiveType::kLinePatch) ? ucode::tess_topo_line
                                                                : ucode::tess_topo_triangle);
  const bool is_immediate = (info.index_source == IndexSource::kImmediate);
  const bool adaptive_guest_factors = (tess_mode == TessellationMode::kAdaptive) &&
                                      info.is_indexed() &&
                                      (info.index_format == IndexFormat::kInt32);
  // Authentic ATI Xenos R500 patch-indexing classification:
  //   - Adaptive + 32-bit IB: IB carries per-patch float tessellation factors (not indices);
  //     patch_index = patch_id + base_vertex.
  //   - Explicit (major_mode == kExplicit): each patch consumes cp_per_patch control-point
  //     indices (from IB when indexed, or sequential patch_id*cp+k when auto-indexed) in r[1].
  //   - Implicit (major_mode == kImplicit): 1 patch per entry (index_count patches); when
  //     indexed, IB[patch_id] supplies the patch index; QuadPatch passes (QUADID, patch_index).
  const bool cp_indexed_patches =
      !adaptive_guest_factors && (info.major_mode == MajorMode::kExplicit);
  const bool indexed_patch_ids =
      !adaptive_guest_factors && !cp_indexed_patches && info.is_indexed();

  std::uint64_t imm_gpu_addr = (context.GuestRamGpuAddress() != 0U)
                                   ? context.GuestRamGpuAddress()
                                   : context.impl()->constant_ring_gpu_base;
  if (is_immediate && info.index_count > 0U) {
    const bool is_u32 = (info.index_format == IndexFormat::kInt32);
    const std::size_t raw_bytes = static_cast<std::size_t>(info.index_count) * (is_u32 ? 4U : 2U);
    const std::size_t staged_bytes =
        xello::base::AlignUp(std::max<std::size_t>(raw_bytes, 4U), static_cast<std::size_t>(4U));
    const ConstantRingSlice imm_slice = context.AllocateConstants(staged_bytes, 16U);
    if (!imm_slice.valid()) {
      return false;
    }
    std::memset(imm_slice.cpu_ptr, 0, staged_bytes);
    if (is_u32) {
      auto* dst = static_cast<std::uint32_t*>(imm_slice.cpu_ptr);
      for (std::uint32_t i = 0U; i < info.index_count; ++i) {
        const std::uint32_t raw = (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
        dst[i] = GpuEndianSwap32(raw, info.index_endian);
      }
    } else {
      auto* dst = static_cast<std::uint16_t*>(imm_slice.cpu_ptr);
      for (std::uint32_t i = 0U; i < info.index_count; ++i) {
        dst[i] = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
      }
    }
    imm_gpu_addr = imm_slice.gpu_address;
  }

  std::uint32_t adaptive_stride_floats = 6U;
  if (adaptive_guest_factors) {
    if (info.primitive_type == PrimitiveType::kLinePatch) {
      adaptive_stride_floats = (info.index_count >= patch_count * 2U) ? 2U : 1U;
    } else if (info.primitive_type == PrimitiveType::kQuadPatch) {
      adaptive_stride_floats = (info.index_count >= patch_count * 6U) ? 6U : 4U;
    } else {
      adaptive_stride_floats = (info.index_count >= patch_count * 6U) ? 6U : 3U;
    }
  }

  ucode::XelloTessDrawParamsLayout tp{};
  tp.patch_topology = patch_topo;
  tp.tess_mode = static_cast<std::uint32_t>(tess_mode);
  tp.patch_count = patch_count;
  tp.flags = (info.is_indexed() ? ucode::tess_flag_indexed : 0U) |
             ((info.index_format == IndexFormat::kInt32) ? ucode::tess_flag_index32 : 0U) |
             (adaptive_guest_factors ? ucode::tess_flag_adaptive_guest_factors : 0U) |
             (is_immediate ? ucode::tess_flag_immediate_data : 0U) |
             (indexed_patch_ids ? ucode::tess_flag_patch_index_from_ib : 0U) |
             (cp_indexed_patches ? ucode::tess_flag_cp_indexed_patches : 0U);
  tp.index_base_bytes =
      is_immediate ? 0U : (info.index_buffer_phys_addr & xello::memory::physical_address_mask);
  tp.index_endian = is_immediate ? static_cast<std::uint32_t>(Endian::kNone)
                                 : static_cast<std::uint32_t>(info.index_endian);
  tp.index_count = info.index_count;
  tp.base_vertex = info.base_vertex;
  tp.min_tess_level = eff_min;
  tp.max_tess_level = eff_max;
  tp.uniform_tess_level = eff_max;
  tp.adaptive_factors_stride_floats = adaptive_stride_floats;
  tp.edge_factors = {eff_max, eff_max, eff_max, eff_max};
  tp.inside_factor_u = eff_max;
  tp.inside_factor_v = eff_max;
  tp.adaptive_factors_base_bytes = tp.index_base_bytes;
  tp.adaptive_factors_endian = tp.index_endian;

  *out_params = tp;
  *out_imm_gpu_addr = imm_gpu_addr;
  return true;
}

// Sprint #11: Executes the guest's translated domain VS (`xenos_domain_eval` via
// `xenos_tess_object_main` + `xenos_tess_{tri,line}_mesh_main`) and guest's translated PS
// (all 16 StageInOut interpolators, Tier-A and Tier-B ROV) on MTL4MeshRenderPipelineDescriptor.
bool Metal4GraphicsSystem::Impl::TryDispatchGuestTessMeshDrawLocked(const DrawCallInfo& info,
                                                                    RegisterFile& regs,
                                                                    TessellationMode tess_mode,
                                                                    float eff_min, float eff_max,
                                                                    std::uint32_t patch_count) {
  const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
  if (active_vs_hash == 0U || edram_mode == EdramMode::kNop) {
    return false;
  }
  if (active_ps_hash == 0U && edram_mode != EdramMode::kDepthOnly) {
    return false;
  }
  if (regs.rb_color_mask().raw == 0U && !IsDepthStencilActive(regs) && !active_vs_uses_memexport &&
      !active_ps_uses_memexport && !viz_query_active && !zpd_counting_active) {
    return true;
  }

  if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
    BindTexturesBeforeRenderPassLocked(regs);
  }
  if (active_vs_rgb_vfetch_count != 0U &&
      context.impl()->TransientViewSlotsRemaining() < active_vs_rgb_vfetch_count + 64U) {
    (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!EnsureFrameActiveLocked()) {
      return false;
    }
    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
  }

  if (active_render_encoder != nil &&
      barrier_tracker.NeedsRenderEncoderSplitForRead(
          ResourceDomain::kGuestRam, GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment,
          /*aliased_read=*/true)) {
    EndRenderEncoderLocked();
  }

  if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, FastClearRemapMode::kNone, &info)) {
    return false;
  }

  const bool is_line_patch = (info.primitive_type == PrimitiveType::kLinePatch);
  RenderPipelineKey key = BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true,
                                                       /*rov_mode=*/active_pass_is_rov);
  id<MTLRenderPipelineState> pso = nil;
  if (last_guest_tess_pso != nil && last_guest_tess_is_line == is_line_patch &&
      key == last_guest_tess_key) {
    pso = last_guest_tess_pso;
  } else {
    const RenderPipelineLookupResult pso_res =
        pipeline_cache.GetOrCreateGuestTessPipeline(key, is_line_patch);
    if (!pso_res.ok) {
      return false;
    }
    pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
    if (pso == nil) {
      return false;
    }
    last_guest_tess_key = key;
    last_guest_tess_is_line = is_line_patch;
    last_guest_tess_pso = pso;
  }

  const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

  if (active_vs_rgb_vfetch_count != 0U) {
    BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr);
  }

  const auto flush_and_restore_tess_mesh_state = [&]() -> bool {
    constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
    (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!EnsureFrameActiveLocked()) {
      return false;
    }
    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, FastClearRemapMode::kNone,
                                   &info)) {
      return false;
    }
    const RenderPipelineKey retry_key = BuildRenderPipelineKeyLocked(
        regs, /*raster_enabled=*/true, /*rov_mode=*/active_pass_is_rov);
    if (retry_key != key) {
      key = retry_key;
      const RenderPipelineLookupResult pso_res =
          pipeline_cache.GetOrCreateGuestTessPipeline(key, is_line_patch);
      if (!pso_res.ok) {
        return false;
      }
      pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
      if (pso == nil) {
        return false;
      }
      last_guest_tess_key = key;
      last_guest_tess_is_line = is_line_patch;
      last_guest_tess_pso = pso;
    }
    regs.MarkAllDirty();
    const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
    if (active_vs_rgb_vfetch_count != 0U) {
      BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr);
    }
    if (!UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex)) {
      return false;
    }
    ApplyDynamicRenderStateLocked(regs, retry_dirty);
    return true;
  };

  if (!UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex)) {
    if (!flush_and_restore_tess_mesh_state()) {
      constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "TryDispatchGuestTessMeshDrawLocked: constant ring exhausted after flush");
      return false;
    }
  } else {
    ApplyDynamicRenderStateLocked(regs, dirty_flags);
  }

  ucode::XelloTessDrawParamsLayout tp{};
  std::uint64_t imm_gpu_addr = 0U;
  ConstantRingSlice tp_slice{};
  for (int attempt = 0; attempt < 2; ++attempt) {
    const bool built = BuildGuestTessDrawParamsLocked(info, tess_mode, eff_min, eff_max,
                                                      patch_count, &tp, &imm_gpu_addr);
    if (built) {
      tp_slice = context.AllocateConstants(sizeof(ucode::XelloTessDrawParamsLayout), 256U);
    }
    if (built && tp_slice.valid()) {
      if (info.index_source == IndexSource::kImmediate && info.index_count > 0U) {
        indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
      }
      std::memcpy(tp_slice.cpu_ptr, &tp, sizeof(tp));
      break;
    }
    if (attempt == 0 && flush_and_restore_tess_mesh_state()) {
      continue;
    }
    constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "TryDispatchGuestTessMeshDrawLocked: constant ring exhausted for tess params");
    return false;
  }

  (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                  ResourceDomain::kGuestRam,
                                  GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment,
                                  /*aliased_read=*/true);

  id<MTL4ArgumentTable> mesh_tbl = context.impl()->vertex_argument_table;
  [mesh_tbl setAddress:tp_slice.gpu_address atIndex:ucode::tess_draw_params_buffer_index];
  [mesh_tbl setAddress:imm_gpu_addr atIndex:ucode::tess_immediate_buffer_index];

  SyncVisibilityResultModeLocked(regs);

  [active_render_encoder setRenderPipelineState:pso];
  [active_render_encoder setArgumentTable:mesh_tbl
                                 atStages:(MTLRenderStageObject | MTLRenderStageMesh)];
  [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                 atStages:MTLRenderStageFragment];

  [active_render_encoder
             drawMeshThreadgroups:MTLSizeMake(patch_count, 1, 1)
      threadsPerObjectThreadgroup:MTLSizeMake(ucode::tess_object_threads_per_threadgroup, 1, 1)
        threadsPerMeshThreadgroup:MTLSizeMake(ucode::tess_mesh_threads_per_threadgroup, 1, 1)];

  if (active_vs_uses_memexport || active_ps_uses_memexport) {
    const GpuStage writer_stage =
        active_ps_uses_memexport ? (GpuStage::kMesh | GpuStage::kFragment) : GpuStage::kMesh;
    barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, writer_stage,
                                /*resource_aliased=*/true);
    const BarrierRecord prod_bar = barrier_tracker.PlanProducerBarrier(
        ResourceDomain::kGuestRam, writer_stage,
        GpuStage::kVertex | GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment |
            GpuStage::kDispatch | GpuStage::kBlit,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(active_render_encoder, prod_bar);
    MarkMemExportDirtyPagesLocked();
    memexport_draws.fetch_add(1U, std::memory_order_relaxed);
    memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
    frame_has_memexport = true;
    frame_has_gpu_memory_writes = true;
  }

  argument_tables_dirty = true;
  last_bound_pso = nil;
  pipeline_dirty = true;
  if (active_pass_is_rov) {
    barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                /*resource_aliased=*/true);
  } else {
    barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    color_dirty_for_readback = true;
  }
  tess_draws.fetch_add(1U, std::memory_order_relaxed);
  mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
  guest_mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
  draws_executed.fetch_add(1U, std::memory_order_relaxed);
  frame_has_draws = true;
  RecordDrawForZpdLocked(regs);
  swapped_since_last_draw = false;
  return true;
}

// Sprint #11: Executes the guest's translated domain VS (`xenos_domain_eval`) inside a 2D
// MTL4ComputeCommandEncoder kernel (`xenos_tess_memexport_main`) for EdramMode::kNop
// tessellation + memexport draws (supporting Discrete, Continuous, and Adaptive guest factors).
bool Metal4GraphicsSystem::Impl::TryDispatchGuestTessComputeDrawLocked(const DrawCallInfo& info,
                                                                       RegisterFile& regs,
                                                                       TessellationMode tess_mode,
                                                                       float eff_min, float eff_max,
                                                                       std::uint32_t patch_count) {
  if (active_vs_hash == 0U || !active_vs_uses_memexport || !context.HasGuestRamBuffer()) {
    return false;
  }

  const ComputePipelineLookupResult pso_res =
      pipeline_cache.GetOrCreateGuestTessComputePipeline(active_vs_hash);
  if (!pso_res.ok) {
    return false;
  }
  id<MTLComputePipelineState> comp_pso =
      LookupComputePipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
  if (comp_pso == nil) {
    return false;
  }

  EndRenderEncoderLocked();
  if (!EnsureFrameActiveLocked()) {
    return false;
  }

  if (active_vs_texture_mask != 0U) {
    BindTexturesBeforeRenderPassLocked(regs, /*also_bind_compute=*/true);
  }
  if (active_vs_rgb_vfetch_count != 0U) {
    BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr, /*also_bind_compute=*/true);
  }

  PopulateSystemConstants(regs, info.base_vertex, edram_rt_width, edram_rt_height,
                          GetConfiguredHalfPixelOffset(), &cached_sys_layout);
  const auto vs_raw = regs.VsConstantsRaw();
  PackFetchConstants(regs, &cached_fetch_layout);
  PopulateMemExportStreamsLocked(regs, &cached_fetch_layout);

  ConstantRingSlice sys_slice{};
  ConstantRingSlice vs_slice{};
  ConstantRingSlice fetch_slice{};
  ConstantRingSlice tp_slice{};
  ucode::XelloTessDrawParamsLayout tp{};
  std::uint64_t imm_gpu_addr = 0U;
  for (int attempt = 0; attempt < 2; ++attempt) {
    sys_slice = context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
    vs_slice = context.AllocateConstants(vs_raw.size_bytes(), 256U);
    fetch_slice = context.AllocateConstants(sizeof(ucode::XelloFetchConstantsLayout), 256U);
    bool built = false;
    if (sys_slice.valid() && vs_slice.valid() && fetch_slice.valid()) {
      built = BuildGuestTessDrawParamsLocked(info, tess_mode, eff_min, eff_max, patch_count, &tp,
                                             &imm_gpu_addr);
      if (built) {
        tp_slice = context.AllocateConstants(sizeof(ucode::XelloTessDrawParamsLayout), 256U);
      }
    }
    if (sys_slice.valid() && vs_slice.valid() && fetch_slice.valid() && built && tp_slice.valid()) {
      if (info.index_source == IndexSource::kImmediate && info.index_count > 0U) {
        indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
      }
      std::memcpy(sys_slice.cpu_ptr, &cached_sys_layout, sizeof(cached_sys_layout));
      std::memcpy(vs_slice.cpu_ptr, vs_raw.data(), vs_raw.size_bytes());
      std::memcpy(fetch_slice.cpu_ptr, &cached_fetch_layout, sizeof(cached_fetch_layout));
      std::memcpy(tp_slice.cpu_ptr, &tp, sizeof(tp));
      break;
    }
    if (attempt == 0) {
      constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
      (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (EnsureFrameActiveLocked()) {
        if (active_vs_texture_mask != 0U) {
          BindTexturesBeforeRenderPassLocked(regs, /*also_bind_compute=*/true);
        }
        if (active_vs_rgb_vfetch_count != 0U) {
          BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr,
                                            /*also_bind_compute=*/true);
        }
        continue;
      }
    }
    constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "TryDispatchGuestTessComputeDrawLocked: constant ring exhausted after flush");
    return false;
  }

  const std::uint32_t max_segs = ComputeTessFactor(eff_max, tess_mode, eff_min, eff_max).segments;
  std::uint32_t max_verts_per_patch = max_segs + 1U;
  if (info.primitive_type == PrimitiveType::kTrianglePatch) {
    max_verts_per_patch = ((max_segs + 1U) * (max_segs + 2U)) / 2U;
  } else if (info.primitive_type == PrimitiveType::kQuadPatch) {
    max_verts_per_patch = (max_segs + 1U) * (max_segs + 1U);
  }
  if (max_verts_per_patch == 0U || patch_count == 0U) {
    return true;
  }

  id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  comp_enc.label = @"Xello-GuestTessComputeMemExport";

  barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
  (void)EmitReadBarriersOnEncoder(comp_enc, &barrier_tracker, ResourceDomain::kGuestRam,
                                  GpuStage::kDispatch, /*aliased_read=*/true);

  id<MTL4ArgumentTable> comp_tbl = context.impl()->compute_argument_table;
  [comp_tbl setAddress:sys_slice.gpu_address atIndex:ucode::system_constants_buffer_index];
  [comp_tbl setAddress:vs_slice.gpu_address atIndex:ucode::float_constants_buffer_index];
  [comp_tbl setAddress:fetch_slice.gpu_address atIndex:ucode::fetch_constants_buffer_index];
  [comp_tbl setAddress:context.GuestRamGpuAddress() atIndex:ucode::guest_ram_buffer_index];
  [comp_tbl setAddress:tp_slice.gpu_address atIndex:ucode::tess_draw_params_buffer_index];
  [comp_tbl setAddress:imm_gpu_addr atIndex:ucode::tess_immediate_buffer_index];

  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:comp_pso];
  const auto tg_x = std::min<NSUInteger>(
      {static_cast<NSUInteger>(max_verts_per_patch), 64U, comp_pso.maxTotalThreadsPerThreadgroup});
  [comp_enc dispatchThreads:MTLSizeMake(max_verts_per_patch, patch_count, 1)
      threadsPerThreadgroup:MTLSizeMake(std::max<NSUInteger>(1U, tg_x), 1, 1)];

  barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                              /*resource_aliased=*/true);
  const BarrierRecord prod_bar = barrier_tracker.PlanProducerBarrier(
      ResourceDomain::kGuestRam, GpuStage::kDispatch,
      GpuStage::kVertex | GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment |
          GpuStage::kDispatch | GpuStage::kBlit,
      BarrierVisibility::kDeviceAndAlias);
  EmitBarrierOnEncoder(comp_enc, prod_bar);
  [comp_enc endEncoding];
  barrier_tracker.EndEncoder();

  MarkMemExportDirtyPagesLocked();
  tess_draws.fetch_add(1U, std::memory_order_relaxed);
  memexport_draws.fetch_add(1U, std::memory_order_relaxed);
  memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
  draws_executed.fetch_add(1U, std::memory_order_relaxed);
  frame_has_draws = true;
  frame_has_memexport = true;
  frame_has_gpu_memory_writes = true;
  swapped_since_last_draw = false;
  return true;
}

bool Metal4GraphicsSystem::Impl::TryDispatchMeshOrTessDrawLocked(const DrawCallInfo& info,
                                                                 RegisterFile& regs) {
  if (!config.enable_mesh_pipelines || !mesh_pipeline_manager.IsInitialized()) {
    return false;
  }

  const bool is_tess = IsTessPatchPrimitive(info.primitive_type);
  const bool is_rect_quad = IsRectOrQuadPrimitive(info.primitive_type);
  const bool is_point = (info.primitive_type == PrimitiveType::kPointList);

  if (!is_tess && !is_rect_quad && !is_point) {
    return false;
  }

  const VertexFetchConstant vfc0 = regs.GetVertexFetchConstant(0U);
  std::uint32_t vb_phys = 0U;
  if (!CommandProcessor::NormalizePhysicalAddress(vfc0.address(), &vb_phys)) {
    vb_phys = vfc0.address() & xello::memory::physical_address_mask;
  }

  const bool reset_enabled = (regs.pa_su_sc_mode_cntl().raw & (1U << 21U)) != 0U;
  const std::uint32_t reset_index = regs.Read(Register::kVgtMultiPrimIbResetIndx);

  if (is_tess) {
    if (IsFaceCullableTopology(info.primitive_type) &&
        regs.pa_su_sc_mode_cntl().cull_mode() == CullMode::kFrontAndBack &&
        !active_vs_uses_memexport) {
      front_and_back_culled_draws.fetch_add(1U, std::memory_order_relaxed);
      return true;
    }
    const std::uint32_t hos_cntl = regs.Read(Register::kVgtHosCntl);
    const TessellationMode tess_mode = DecodeVgtHosTessMode(hos_cntl);
    const auto min_lvl = std::bit_cast<float>(regs.Read(Register::kVgtHosMinTessLevel));
    const auto max_lvl = std::bit_cast<float>(regs.Read(Register::kVgtHosMaxTessLevel));
    const float eff_min = (std::isfinite(min_lvl) && min_lvl >= 1.0F) ? min_lvl : 1.0F;
    const float eff_max = (std::isfinite(max_lvl) && max_lvl >= eff_min) ? max_lvl : 16.0F;

    const std::uint32_t cp_per_patch =
        (info.primitive_type == PrimitiveType::kQuadPatch)
            ? 4U
            : ((info.primitive_type == PrimitiveType::kLinePatch) ? 2U : 3U);
    const bool adaptive_guest_factors = (tess_mode == TessellationMode::kAdaptive) &&
                                        info.is_indexed() &&
                                        (info.index_format == IndexFormat::kInt32);
    const bool implicit_patch_count =
        (info.major_mode == MajorMode::kImplicit) && !adaptive_guest_factors;
    const std::uint32_t patch_count =
        implicit_patch_count ? std::max<std::uint32_t>(1U, info.index_count)
                             : std::max<std::uint32_t>(1U, info.index_count / cp_per_patch);

    const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
    if (edram_mode == EdramMode::kNop) {
      // Sprint #11: Prefer executing the guest's translated domain VS (`xenos_domain_eval`) on
      // MTL4ComputeCommandEncoder whenever a guest memexport VS is active; fall back cleanly to
      // MeshPipelineManager (`kLinear`) only when no guest memexport VS is bound.
      if (active_vs_hash != 0U && active_vs_uses_memexport &&
          TryDispatchGuestTessComputeDrawLocked(info, regs, tess_mode, eff_min, eff_max,
                                                patch_count)) {
        return true;
      }
    } else if (active_vs_hash != 0U &&
               (active_ps_hash != 0U || edram_mode == EdramMode::kDepthOnly)) {
      // Sprint #11: Prefer executing the guest's translated domain VS (`xenos_domain_eval`) +
      // guest's translated PS (all 16 StageInOut interpolators, Tier-A and Tier-B ROV) on
      // MTL4MeshRenderPipelineDescriptor; fall back to kLinear only when no guest VS is active.
      if (TryDispatchGuestTessMeshDrawLocked(info, regs, tess_mode, eff_min, eff_max,
                                             patch_count)) {
        return true;
      }
    }

    TessPatchMeshDrawRequest treq{};
    treq.patch_type = info.primitive_type;
    treq.tess_mode = tess_mode;
    treq.eval_mode = TessellationEvalMode::kLinear;
    treq.vertex_base_bytes = vb_phys;
    treq.vertex_stride_bytes = 32U;
    treq.vertex_endian = vfc0.endian();
    treq.indexed = info.is_indexed();
    treq.index_format = info.index_format;
    treq.index_base_bytes = info.index_buffer_phys_addr & xello::memory::physical_address_mask;
    treq.index_endian = info.index_endian;
    treq.patch_count = patch_count;
    treq.control_points_per_patch = cp_per_patch;
    treq.base_vertex = info.base_vertex;
    treq.min_tess_level = eff_min;
    treq.max_tess_level = eff_max;
    treq.uniform_tess_level = eff_max;
    treq.edge_factors = {eff_max, eff_max, eff_max, eff_max};
    treq.inside_factors = {eff_max, eff_max};
    if (tess_mode == TessellationMode::kAdaptive && info.index_source == IndexSource::kDma &&
        info.index_format == IndexFormat::kInt32) {
      treq.adaptive_factors_from_guest = true;
      treq.adaptive_factors_base_bytes = treq.index_base_bytes;
      treq.adaptive_factors_endian = info.index_endian;
      treq.indexed = false;
    }

    if (edram_mode == EdramMode::kNop) {
      // Rasterization-disabled tessellation -> unified MTL4ComputeCommandEncoder memexport!
      EndRenderEncoderLocked();
      if (!EnsureFrameActiveLocked()) {
        return true;
      }
      PopulateMemExportStreamsLocked(regs, &cached_fetch_layout);
      const auto sc0 = cached_fetch_layout.memexport_streams[0];
      TessMemexportComputeRequest mreq{};
      mreq.patch = treq;
      mreq.memexport_base_bytes = (sc0[0] & 0x07FFFFFFU) << 2U;
      const std::uint32_t exp_stride = (sc0[2] >> 16U) & 0xFFU;
      mreq.memexport_stride_bytes = (exp_stride != 0U) ? (exp_stride * 4U) : 32U;
      mreq.memexport_endian = static_cast<Endian>((sc0[2] >> 6U) & 0x3U);
      mreq.memexport_max_vertices = sc0[1];
      if (mesh_pipeline_manager.EncodeTessMemexportCompute(mreq, &barrier_tracker)) {
        MarkMemExportDirtyPagesLocked();
        tess_draws.fetch_add(1U, std::memory_order_relaxed);
        memexport_draws.fetch_add(1U, std::memory_order_relaxed);
        memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
        draws_executed.fetch_add(1U, std::memory_order_relaxed);
        frame_has_draws = true;
        frame_has_memexport = true;
        frame_has_gpu_memory_writes = true;
      }
      return true;
    }

    // Bind guest PS textures before render pass if a guest PS is active on tessellation.
    if (active_ps_hash != 0U && active_ps_texture_mask != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }

    if (active_render_encoder != nil &&
        barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                       GpuStage::kObject | GpuStage::kMesh,
                                                       /*aliased_read=*/false)) {
      EndRenderEncoderLocked();
    }

    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
      return true;
    }
    const std::uint32_t dirty = regs.ConsumeDirtyFlags();
    ApplyDynamicRenderStateLocked(regs, dirty);
    treq.target.color_format = active_edram_pass.color_formats[0];
    treq.target.sample_count = active_edram_pass.sample_count;
    treq.target.write_mask = regs.rb_color_mask().write_mask(0U);
    treq.target.alpha_to_coverage = regs.rb_color_control().alpha_to_mask_enable();

    // D3D9-GAP-07: Bind guest's translated PS as fragmentFunctionDescriptor on tessellation
    // when active and compatible with tess_patch_mesh's interp0..3 outputs.
    ResolvedGuestFragmentFunction guest_ps{};
    if (active_ps_hash != 0U) {
      const SqProgramCntl prog = regs.sq_program_cntl();
      const ucode::InterpolatorQualifierMasks interp_q =
          ucode::ComputeInterpolatorQualifierMasks(regs);
      guest_ps = LookupGuestFragmentFunctionInternal(
          pipeline_cache, active_ps_hash, prog.param_gen(),
          static_cast<std::uint8_t>(regs.sq_context_misc().param_gen_pos()), interp_q.flat_mask,
          interp_q.centroid_mask);
      if (guest_ps.valid && (guest_ps.interpolator_mask & ~0x000FU) == 0U) {
        bool constants_ok = UploadDirtyConstantsLocked(regs, dirty, info.base_vertex);
        if (!constants_ok) {
          constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
          (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
          if (EnsureFrameActiveLocked()) {
            if (active_ps_texture_mask != 0U) {
              BindTexturesBeforeRenderPassLocked(regs);
            }
            if (EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
              regs.MarkAllDirty();
              const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
              ApplyDynamicRenderStateLocked(regs, retry_dirty);
              constants_ok = UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex);
            }
          }
          if (!constants_ok) {
            constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
            XELLO_LOG_WARN(
                xello::base::LogCategory::kGpu,
                "TryDispatchMeshOrTessDrawLocked: constant ring exhausted for fallback guest PS");
            return true;
          }
        }
        treq.target.guest_ps_hash = active_ps_hash;
        treq.target.guest_ps_library = (__bridge void*)guest_ps.library;
        treq.target.guest_ps_entry_name = guest_ps.entry_point_name.data();
      }
    }

    if (mesh_pipeline_manager.EncodeTessPatchMeshDraw((__bridge void*)active_render_encoder, treq,
                                                      &barrier_tracker)) {
      argument_tables_dirty = true;
      last_bound_pso = nil;
      state_force_rebind = true;
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      tess_draws.fetch_add(1U, std::memory_order_relaxed);
      mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
      if (treq.target.guest_ps_hash != 0U) {
        guest_mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
      }
      draws_executed.fetch_add(1U, std::memory_order_relaxed);
      frame_has_draws = true;
      RecordDrawForZpdLocked(regs);
      color_dirty_for_readback = true;
      swapped_since_last_draw = false;
    }
    return true;
  }

  // Check sized kPointList eligibility first (1px point lists go through regular vertex path).
  const std::array<float, 2U> pt_size =
      DecodeXenosPointSizeRegister(regs.Read(Register::kPaSuPointSize));
  if (is_point) {
    const bool is_sized_point =
        (pt_size[0] > 1.0F || pt_size[1] > 1.0F || active_vs_writes_point_size);
    if (!is_sized_point) {
      return false;
    }
  }

  // D3D9-GAP-07: Prefer executing the guest's actual translated VS & PS on
  // MTL4MeshRenderPipelineDescriptor whenever guest shaders are loaded (works for arbitrary
  // vfetch slots/strides, textures, alpha test, stencil, and all 16 interpolators!).
  if (active_vs_hash != 0U && active_ps_hash != 0U) {
    const bool is_quad = (info.primitive_type == PrimitiveType::kQuadList);
    if (TryDispatchGuestMeshDrawLocked(info, regs, is_quad, is_point, pt_size, reset_enabled,
                                       reset_index)) {
      return true;
    }
  }

  // Synthetic unit-test fallback (when no guest shaders are loaded): requires vfc0 32B layout.
  if (active_pass_is_rov || !active_vs_rgb_vfetch_bindings.empty() ||
      info.index_source == IndexSource::kImmediate || active_vs_uses_memexport ||
      active_ps_uses_memexport || vfc0.size_dwords() == 0U) {
    return false;
  }

  if (is_rect_quad) {
    if (active_render_encoder != nil &&
        barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                       GpuStage::kObject | GpuStage::kMesh,
                                                       /*aliased_read=*/false)) {
      EndRenderEncoderLocked();
    }

    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
      return false;
    }
    const std::uint32_t dirty = regs.ConsumeDirtyFlags();
    ApplyDynamicRenderStateLocked(regs, dirty);

    RectQuadMeshDrawRequest rreq{};
    rreq.primitive_type = info.primitive_type;
    rreq.vertex_base_bytes = vb_phys;
    rreq.vertex_stride_bytes = 32U;
    rreq.vertex_endian = vfc0.endian();
    rreq.indexed = info.is_indexed();
    rreq.index_format = info.index_format;
    rreq.index_base_bytes = info.index_buffer_phys_addr & xello::memory::physical_address_mask;
    rreq.index_endian = info.index_endian;
    rreq.index_count = info.index_count;
    rreq.base_vertex = info.base_vertex;
    rreq.reset_enabled = reset_enabled;
    rreq.reset_index = reset_index;
    rreq.provoking_vtx_last = regs.pa_su_sc_mode_cntl().provoking_vtx_last();
    rreq.viewport_width = static_cast<float>(active_pass_canvas_width);
    rreq.viewport_height = static_cast<float>(active_pass_canvas_height);
    rreq.target.color_format = active_edram_pass.color_formats[0];
    rreq.target.sample_count = active_edram_pass.sample_count;
    rreq.target.write_mask = regs.rb_color_mask().write_mask(0U);

    if (mesh_pipeline_manager.EncodeRectQuadMeshDraw((__bridge void*)active_render_encoder, rreq,
                                                     &barrier_tracker)) {
      argument_tables_dirty = true;
      last_bound_pso = nil;
      state_force_rebind = true;
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
      converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
      draws_executed.fetch_add(1U, std::memory_order_relaxed);
      frame_has_draws = true;
      RecordDrawForZpdLocked(regs);
      color_dirty_for_readback = true;
      swapped_since_last_draw = false;
      return true;
    }
    return false;
  }

  if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
    return false;
  }
  const std::uint32_t dirty = regs.ConsumeDirtyFlags();
  ApplyDynamicRenderStateLocked(regs, dirty);

  const std::array<float, 2U> pt_minmax =
      DecodeXenosPointMinMaxRegister(regs.Read(Register::kPaSuPointMinMax));
  PointSpriteMeshDrawRequest preq{};
  preq.vertex_base_bytes = vb_phys;
  preq.vertex_stride_bytes = 32U;
  preq.vertex_endian = vfc0.endian();
  preq.indexed = info.is_indexed();
  preq.index_format = info.index_format;
  preq.index_base_bytes = info.index_buffer_phys_addr & xello::memory::physical_address_mask;
  preq.index_endian = info.index_endian;
  preq.point_count = info.index_count;
  preq.base_vertex = info.base_vertex;
  preq.reset_enabled = reset_enabled;
  preq.reset_index = reset_index;
  preq.point_width_px = (pt_size[0] > 0.0F) ? pt_size[0] : 1.0F;
  preq.point_height_px = (pt_size[1] > 0.0F) ? pt_size[1] : 1.0F;
  preq.min_size_px = (pt_minmax[0] > 0.0F) ? pt_minmax[0] : 1.0F;
  preq.max_size_px = (pt_minmax[1] >= preq.min_size_px) ? pt_minmax[1] : 256.0F;
  preq.viewport_width = static_cast<float>(active_pass_canvas_width);
  preq.viewport_height = static_cast<float>(active_pass_canvas_height);
  preq.target.color_format = active_edram_pass.color_formats[0];
  preq.target.sample_count = active_edram_pass.sample_count;
  preq.target.write_mask = regs.rb_color_mask().write_mask(0U);

  if (mesh_pipeline_manager.EncodePointSpriteMeshDraw((__bridge void*)active_render_encoder, preq,
                                                      &barrier_tracker)) {
    argument_tables_dirty = true;
    last_bound_pso = nil;
    state_force_rebind = true;
    barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
    draws_executed.fetch_add(1U, std::memory_order_relaxed);
    frame_has_draws = true;
    RecordDrawForZpdLocked(regs);
    color_dirty_for_readback = true;
    swapped_since_last_draw = false;
    return true;
  }
  return false;
}

void Metal4GraphicsSystem::OnDraw(const DrawCallInfo& info) {
  if (!impl_->initialized.load(std::memory_order_acquire) || info.index_count == 0U ||
      impl_->command_processor == nullptr) {
    return;
  }

  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    // CRIT-04: Guarantee frame slot is active before any texture/mesh/constant transient view
    // allocation so BeginFrame() can never reset transient_view_slot_offset after Draw 1 binds!
    if (!impl_->EnsureFrameActiveLocked()) {
      return;
    }
    RegisterFile& regs = impl_->command_processor->register_file();
    impl_->MaybeGrowEdramCanvasForDrawLocked(regs);

    // Route kRectangleList, kQuadList, sized kPointList, and kTrianglePatch/kQuadPatch/kLinePatch
    // through Metal 4.1 Object+Mesh (MTL4MeshRenderPipelineDescriptor) / compute tess+memexport!
    if (impl_->TryDispatchMeshOrTessDrawLocked(info, regs)) {
      return;
    }

    const bool needs_prim_conv = PrimitiveNeedsConversion(info.primitive_type);
    const PrimitiveType target_prim_type =
        needs_prim_conv ? ConvertedPrimitiveType(info.primitive_type) : info.primitive_type;
    bool prim_supported = false;
    MTLPrimitiveType mtl_prim = MapPrimitiveType(target_prim_type, &prim_supported);
    if (!prim_supported) {
      return;
    }

    if (impl_->active_vs_hash == 0U) {
      return;
    }

    // D3D9-GAP-12: CullMode::kFrontAndBack culls all faces on face-cullable topologies (skipping
    // rasterization while preserving vertex memexport side effects).
    const PaSuScModeCntl su_mode = regs.pa_su_sc_mode_cntl();
    const bool cull_all_faces = (su_mode.cull_mode() == CullMode::kFrontAndBack) &&
                                IsFaceCullableTopology(info.primitive_type);
    if (cull_all_faces && !impl_->active_vs_uses_memexport) {
      impl_->front_and_back_culled_draws.fetch_add(1U, std::memory_order_relaxed);
      return;
    }

    // D3D9-GAP-12: Explicit dual-mode FillMode::kPoint (D3DFILL_POINT) renders polygon vertices as
    // points when PA_SU_SC_MODE_CNTL::poly_mode != 0.
    const bool point_fill_override =
        (su_mode.poly_mode() != 0U) && (su_mode.polymode_front_ptype() == FillMode::kPoint) &&
        (mtl_prim == MTLPrimitiveTypeTriangle || mtl_prim == MTLPrimitiveTypeTriangleStrip);
    if (point_fill_override) {
      mtl_prim = MTLPrimitiveTypePoint;
    }

    const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
    const bool depth_active_now = IsDepthStencilActive(regs);
    const bool pure_vs_memexport =
        impl_->active_vs_uses_memexport && !impl_->active_ps_uses_memexport &&
        !impl_->viz_query_active && !impl_->zpd_counting_active &&
        ((edram_mode == EdramMode::kNop) || (regs.rb_color_mask().raw == 0U && !depth_active_now));
    const bool raster_enabled = !cull_all_faces && !pure_vs_memexport &&
                                (edram_mode != EdramMode::kNop) && (impl_->active_ps_hash != 0U);
    if (raster_enabled && impl_->active_ps_hash == 0U) {
      return;
    }

    // Skip pure no-op draws (D3D9 device init / inter-pass dummy draws with RB_COLOR_MASK == 0,
    // depth/stencil inactive, no memexport, no occlusion queries) so they never open spurious
    // render passes or poison EdramTileTracker with stale format/MSAA state.
    if (edram_mode != EdramMode::kNop && regs.rb_color_mask().raw == 0U && !depth_active_now &&
        !impl_->active_vs_uses_memexport && !impl_->active_ps_uses_memexport &&
        !impl_->viz_query_active && !impl_->zpd_counting_active) {
      return;
    }

    // Resolve and GPU-untile any dirty texture cache bindings BEFORE opening/continuing render
    // pass.
    if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
      impl_->BindTexturesBeforeRenderPassLocked(regs);
    }
    if (impl_->active_vs_rgb_vfetch_count != 0U &&
        impl_->context.impl()->TransientViewSlotsRemaining() <
            impl_->active_vs_rgb_vfetch_count + 64U) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!impl_->EnsureFrameActiveLocked()) {
        return;
      }
      if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
        impl_->BindTexturesBeforeRenderPassLocked(regs);
      }
    }

    if (impl_->active_render_encoder != nil &&
        impl_->barrier_tracker.NeedsRenderEncoderSplitForRead(
            ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
            /*aliased_read=*/false)) {
      impl_->EndRenderEncoderLocked();
    }

    const bool encoder_ready =
        pure_vs_memexport ? impl_->EnsureAttachmentlessMemexportEncoderLocked()
                          : impl_->EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false,
                                                             FastClearRemapMode::kNone, &info);
    if (!encoder_ready) {
      return;
    }
    (void)EmitReadBarriersOnEncoder(impl_->active_render_encoder, &impl_->barrier_tracker,
                                    ResourceDomain::kGuestRam,
                                    GpuStage::kVertex | GpuStage::kFragment);

    if (impl_->argument_tables_dirty) {
      [impl_->active_render_encoder setArgumentTable:impl_->context.impl()->vertex_argument_table
                                            atStages:MTLRenderStageVertex];
      [impl_->active_render_encoder setArgumentTable:impl_->context.impl()->fragment_argument_table
                                            atStages:MTLRenderStageFragment];
      impl_->argument_tables_dirty = false;
    }

    const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

    // Check if pipeline lookup is needed (skipped entirely on steady-state draw hot path!).
    const std::uint64_t spec_gen = impl_->pipeline_cache.SpecializationGeneration();
    const bool blend_or_rt_dirty =
        (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kShaderConfig) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer))) != 0U;

    const bool effective_depth_only =
        (edram_mode == EdramMode::kDepthOnly) &&
        (impl_->active_pass_is_rov || impl_->active_pass_is_attachmentless_memexport ||
         impl_->active_edram_pass.color_target_mask == 0U);
    if (impl_->pipeline_dirty || impl_->last_bound_pso == nil || blend_or_rt_dirty ||
        spec_gen != impl_->last_seen_spec_gen ||
        impl_->last_pipeline_key.rov_edram_mode != impl_->active_pass_is_rov ||
        impl_->last_pipeline_key.rasterization_enabled != raster_enabled ||
        impl_->last_pipeline_key.depth_only_pass != effective_depth_only) {
      const RenderPipelineKey key =
          impl_->BuildRenderPipelineKeyLocked(regs, raster_enabled, impl_->active_pass_is_rov);

      if (impl_->pipeline_dirty || impl_->last_bound_pso == nil ||
          spec_gen != impl_->last_seen_spec_gen || key != impl_->last_pipeline_key) {
        const RenderPipelineLookupResult pso_res =
            impl_->pipeline_cache.GetOrCreateRenderPipeline(key);
        if (!pso_res.ok) {
          return;
        }

        if (pso_res.pipeline_handle != impl_->last_pipeline_handle ||
            impl_->last_bound_pso == nil) {
          id<MTLRenderPipelineState> pso =
              LookupPipelineStateObject(impl_->pipeline_cache, pso_res.pipeline_handle);
          if (pso == nil) {
            return;
          }
          [impl_->active_render_encoder setRenderPipelineState:pso];
          impl_->last_bound_pso = pso;
          impl_->last_pipeline_handle = pso_res.pipeline_handle;
        }

        impl_->last_pipeline_key = key;
        impl_->last_seen_spec_gen = spec_gen;
        impl_->pipeline_dirty = false;
      }
    }

    // Stamp read-only Metal 4.1 RGB* texture buffers for eligible 3-component vfetch streams.
    if (impl_->active_vs_rgb_vfetch_count != 0U &&
        (impl_->state_force_rebind ||
         (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U ||
         impl_->NeedsDynamicRgbVFetchRebindLocked(regs))) {
      impl_->BindRgbVFetchTextureBuffersLocked(regs, &info);
    }

    // Upload dirty constant banks into the shared ring buffer (zero Obj-C allocations).
    if (!impl_->UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex)) {
      // Ring slice exhausted mid-frame: flush and retry in the next frame slot cleanly.
      if (!impl_->FlushAndRestoreOnDrawStateLocked(regs, info, pure_vs_memexport, raster_enabled,
                                                   edram_mode)) {
        impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "OnDraw: constant ring exhausted after flush during constant upload");
        return;
      }
    } else {
      if (impl_->state_force_rebind || dirty_flags != 0U || impl_->depth_bounds_dirty ||
          impl_->cached_vp_fast_clear_remap != FastClearRemapMode::kNone) {
        impl_->ApplyDynamicRenderStateLocked(regs, dirty_flags);
      }
      impl_->state_force_rebind = false;
      impl_->SyncVisibilityResultModeLocked(regs);
    }

    // Check whether PrimitiveProcessor index rewriting is required (non-Metal topologies or custom
    // primitive restart index).
    const bool reset_enabled = (regs.pa_su_sc_mode_cntl().raw & (1U << 21U)) != 0U;
    const std::uint32_t reset_index = regs.Read(Register::kVgtMultiPrimIbResetIndx);
    const bool needs_custom_reset_rewrite =
        reset_enabled && info.is_indexed() &&
        ((info.index_format == IndexFormat::kInt16 && (reset_index & 0xFFFFU) != 0xFFFFU) ||
         (info.index_format == IndexFormat::kInt32 &&
          reset_index != metal_primitive_restart_index_32));

    if (needs_prim_conv || needs_custom_reset_rewrite) {
      PrimitiveType converted_dst = target_prim_type;
      PrimitiveConversionResult conv{};
      if (info.is_indexed()) {
        const std::size_t elem_bytes = (info.index_format == IndexFormat::kInt32) ? 4U : 2U;
        const std::size_t raw_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;
        std::span<const std::uint8_t> raw_span{};
        std::uint32_t base_byte_offset = 0U;
        if (info.index_source == IndexSource::kImmediate) {
          const std::size_t needed_bytes =
              xello::base::AlignUp(raw_bytes, static_cast<std::size_t>(4U));
          raw_span = std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(info.inline_indices.data()),
              std::min(needed_bytes, info.inline_indices.size_bytes()));
        } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
          const std::uint32_t masked_phys =
              info.index_buffer_phys_addr & xello::memory::physical_address_mask;
          const std::uint32_t aligned_phys = masked_phys & ~3U;
          base_byte_offset = masked_phys & 3U;
          const std::size_t needed_bytes = xello::base::AlignUp(
              static_cast<std::size_t>(base_byte_offset) + raw_bytes, static_cast<std::size_t>(4U));
          const std::uint64_t avail =
              xello::memory::physical_ram_size - static_cast<std::uint64_t>(aligned_phys);
          raw_span = std::span<const std::uint8_t>(
              impl_->memory->physical_ram_backing_rw() + aligned_phys,
              static_cast<std::size_t>(std::min<std::uint64_t>(needed_bytes, avail)));
        }
        conv = ConvertPrimitiveIndices(info.primitive_type, info.index_format, info.index_endian,
                                       raw_span, info.index_count, reset_enabled, reset_index,
                                       impl_->converted_indices_scratch, &converted_dst,
                                       &impl_->rect_records_scratch, base_byte_offset);
      } else {
        // D3D9-GAP-02: Emit 0-based vertex indices because sys.vfetch_base_vertex applies
        // info.base_vertex exactly once in the translated VS prologue (supporting negative values).
        conv = ConvertPrimitiveIndices(info.primitive_type, info.index_count,
                                       impl_->converted_indices_scratch, &converted_dst,
                                       /*base_index=*/0U, &impl_->rect_records_scratch);
      }

      if (conv.output_index_count == 0U || impl_->converted_indices_scratch.empty()) {
        return;
      }

      bool conv_supported = false;
      MTLPrimitiveType conv_mtl_prim = MapPrimitiveType(converted_dst, &conv_supported);
      if (!conv_supported) {
        return;
      }
      if (point_fill_override && (conv_mtl_prim == MTLPrimitiveTypeTriangle ||
                                  conv_mtl_prim == MTLPrimitiveTypeTriangleStrip)) {
        conv_mtl_prim = MTLPrimitiveTypePoint;
      }

      const std::size_t out_bytes = impl_->converted_indices_scratch.size() * sizeof(std::uint32_t);
      ConstantRingSlice idx_slice = impl_->context.AllocateConstants(out_bytes, 16U);
      if (!idx_slice.valid()) {
        if (impl_->FlushAndRestoreOnDrawStateLocked(regs, info, pure_vs_memexport, raster_enabled,
                                                    edram_mode)) {
          idx_slice = impl_->context.AllocateConstants(out_bytes, 16U);
        }
        if (!idx_slice.valid()) {
          impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
          XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                         "OnDraw: constant ring exhausted for converted index buffer ({} bytes)",
                         out_bytes);
          return;
        }
      }
      std::memcpy(idx_slice.cpu_ptr, impl_->converted_indices_scratch.data(), out_bytes);

      // D3D9-GAP-02: Pass baseVertex:0 so Metal does not double-add VGT_INDX_OFFSET on top of
      // sys.vfetch_base_vertex in the VS prologue.
      [impl_->active_render_encoder
          drawIndexedPrimitives:conv_mtl_prim
                     indexCount:static_cast<NSUInteger>(conv.output_index_count)
                      indexType:MTLIndexTypeUInt32
                    indexBuffer:idx_slice.gpu_address
              indexBufferLength:static_cast<NSUInteger>(out_bytes)
                  instanceCount:1
                     baseVertex:0
                   baseInstance:0];
      impl_->converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
      impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
    } else if (info.is_indexed()) {
      const bool is_u32 = (info.index_format == IndexFormat::kInt32);
      // D3D9-GAP-12: Metal always treats 0xFFFF in 16-bit strip index buffers as a primitive
      // restart cut. When Xenos multi_prim_ib_ena == 0, promote 16-bit strips containing 0xFFFF to
      // MTLIndexTypeUInt32 so vertex 65535 draws without spuriously cutting the strip.
      bool promote_u16_strip_to_u32 = false;
      if (!is_u32 && !reset_enabled &&
          (mtl_prim == MTLPrimitiveTypeTriangleStrip || mtl_prim == MTLPrimitiveTypeLineStrip)) {
        if (info.index_source == IndexSource::kImmediate) {
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            if (FetchIndex16FromWords(info.inline_indices, i, info.index_endian) == 0xFFFFU) {
              promote_u16_strip_to_u32 = true;
              break;
            }
          }
        } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
          const std::uint32_t masked_phys =
              info.index_buffer_phys_addr & xello::memory::physical_address_mask;
          const std::uint8_t* guest_ram_base = impl_->memory->physical_ram_backing_rw();
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            if (FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size, masked_phys, i,
                                  info.index_endian) == 0xFFFFU) {
              promote_u16_strip_to_u32 = true;
              break;
            }
          }
        }
      }

      const MTLIndexType mtl_idx_type =
          (is_u32 || promote_u16_strip_to_u32) ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
      const std::size_t elem_bytes = (is_u32 || promote_u16_strip_to_u32) ? 4U : 2U;
      const std::size_t total_idx_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;

      MTLGPUAddress index_gpu_addr = 0U;
      auto index_buf_len = static_cast<NSUInteger>(total_idx_bytes);

      if (!promote_u16_strip_to_u32 && info.index_source == IndexSource::kDma &&
          info.index_endian == Endian::kNone && impl_->context.HasGuestRamBuffer() &&
          static_cast<std::uint64_t>(info.index_buffer_phys_addr) + total_idx_bytes <=
              impl_->context.GuestRamSizeBytes()) {
        // Zero-copy direct GPU address inside 512 MiB UMA guestRAMBuffer!
        index_gpu_addr = impl_->context.GuestRamGpuAddress() + info.index_buffer_phys_addr;
        impl_->indexed_draws_zero_copy.fetch_add(1U, std::memory_order_relaxed);
      } else {
        // Sprint #13 P0-GPU-01: Serve big-endian DMA index buffers (k8in16/k8in32) and promoted
        // 16-bit DMA strips from the dirty-page-tracked DMA index buffer cache (zero constant-ring
        // pressure!). Fall back to flush-and-retry constant-ring staging for immediate inline
        // indices or uncacheable buffers.
        if (info.index_source == IndexSource::kDma) {
          index_gpu_addr = impl_->ResolveCachedDmaIndexBufferLocked(
              info, is_u32, promote_u16_strip_to_u32, total_idx_bytes);
        }
        if (index_gpu_addr != 0U) {
          if (promote_u16_strip_to_u32) {
            impl_->strip_index_promotions.fetch_add(1U, std::memory_order_relaxed);
          }
          impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        } else {
          ConstantRingSlice idx_slice = impl_->context.AllocateConstants(total_idx_bytes, 16U);
          if (!idx_slice.valid()) {
            if (impl_->FlushAndRestoreOnDrawStateLocked(regs, info, pure_vs_memexport,
                                                        raster_enabled, edram_mode)) {
              idx_slice = impl_->context.AllocateConstants(total_idx_bytes, 16U);
            }
            if (!idx_slice.valid()) {
              impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
              XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                             "OnDraw: constant ring exhausted for staged index buffer ({} bytes)",
                             total_idx_bytes);
              return;
            }
          }
          if (promote_u16_strip_to_u32) {
            auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
            if (info.index_source == IndexSource::kImmediate) {
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = static_cast<std::uint32_t>(
                    FetchIndex16FromWords(info.inline_indices, i, info.index_endian));
              }
            } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
              const std::uint32_t masked_phys =
                  info.index_buffer_phys_addr & xello::memory::physical_address_mask;
              const std::uint8_t* guest_ram_base = impl_->memory->physical_ram_backing_rw();
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = static_cast<std::uint32_t>(
                    FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size, masked_phys,
                                      i, info.index_endian));
              }
            }
            impl_->strip_index_promotions.fetch_add(1U, std::memory_order_relaxed);
          } else if (info.index_source == IndexSource::kImmediate) {
            if (is_u32) {
              auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                const std::uint32_t raw =
                    (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
                dst[i] = GpuEndianSwap32(raw, info.index_endian);
              }
            } else {
              auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
              }
            }
          } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
            const std::uint32_t masked_phys =
                info.index_buffer_phys_addr & xello::memory::physical_address_mask;
            const std::uint8_t* guest_ram_base = impl_->memory->physical_ram_backing_rw();
            if (is_u32) {
              auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = FetchGuestIndex32(guest_ram_base, xello::memory::physical_ram_size,
                                           masked_phys, i, info.index_endian);
              }
            } else {
              auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size,
                                           masked_phys, i, info.index_endian);
              }
            }
          }
          index_gpu_addr = idx_slice.gpu_address;
          impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        }
      }

      // D3D9-GAP-02: Pass baseVertex:0 / vertexStart:0 because sys.vfetch_base_vertex applies
      // VGT_INDX_OFFSET (info.base_vertex, incl. negative offsets) exactly once in the VS prologue.
      [impl_->active_render_encoder drawIndexedPrimitives:mtl_prim
                                               indexCount:info.index_count
                                                indexType:mtl_idx_type
                                              indexBuffer:index_gpu_addr
                                        indexBufferLength:index_buf_len
                                            instanceCount:1
                                               baseVertex:0
                                             baseInstance:0];
    } else {
      [impl_->active_render_encoder drawPrimitives:mtl_prim
                                       vertexStart:0
                                       vertexCount:info.index_count];
      impl_->non_indexed_draws.fetch_add(1U, std::memory_order_relaxed);
    }

    if (impl_->active_pass_is_rov) {
      impl_->barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                         /*resource_aliased=*/true);
    } else {
      impl_->barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    }
    const bool memexport_active =
        impl_->active_vs_uses_memexport || impl_->active_ps_uses_memexport;
    if (memexport_active) {
      const GpuStage prod_stages =
          (impl_->active_vs_uses_memexport ? GpuStage::kVertex : GpuStage::kNone) |
          (impl_->active_ps_uses_memexport ? GpuStage::kFragment : GpuStage::kNone);
      impl_->barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, prod_stages,
                                         /*resource_aliased=*/true);
      // CRIT-03 / Metal 4.1 TBDR rule: On MTL4RenderCommandEncoder, intra-encoder
      // `barrierAfterEncoderStages:` only accepts geometry stages (Vertex | Object | Mesh) in
      // `afterEncoderStages`. For vertex memexport, synchronize intra-pass; for fragment memexport,
      // emit the queue-level producer barrier and end the render encoder so subsequent consumers
      // start a fresh MTLLoadActionLoad pass with queue-level coherence.
      if (impl_->active_vs_uses_memexport) {
        [impl_->active_render_encoder
            barrierAfterEncoderStages:MTLStageVertex
                  beforeEncoderStages:(MTLStageVertex | MTLStageFragment | MTLStageObject |
                                       MTLStageMesh)
                    visibilityOptions:(MTL4VisibilityOptionDevice |
                                       MTL4VisibilityOptionResourceAlias)];
      }
      if (impl_->active_vs_memexport_info.requires_device_alias_barrier ||
          impl_->active_ps_memexport_info.requires_device_alias_barrier) {
        const BarrierRecord prod = impl_->barrier_tracker.PlanProducerBarrier(
            ResourceDomain::kGuestRam, prod_stages,
            GpuStage::kVertex | GpuStage::kFragment | GpuStage::kDispatch | GpuStage::kBlit |
                GpuStage::kObject | GpuStage::kMesh,
            BarrierVisibility::kDeviceAndAlias);
        EmitBarrierOnEncoder(impl_->active_render_encoder, prod);
        if (!prod.IsNoOp()) {
          impl_->memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
        }
      }
      if (impl_->active_ps_uses_memexport) {
        impl_->EndRenderEncoderLocked();
      }
      impl_->MarkMemExportDirtyPagesLocked();
      impl_->frame_has_memexport = true;
      impl_->frame_has_gpu_memory_writes = true;
      impl_->memexport_draws.fetch_add(1U, std::memory_order_relaxed);
    }
    impl_->frame_has_draws = true;
    impl_->RecordDrawForZpdLocked(regs);
    impl_->color_dirty_for_readback = !impl_->active_pass_is_rov;
    impl_->swapped_since_last_draw = false;
    impl_->draws_executed.fetch_add(1U, std::memory_order_relaxed);
  }
}

}  // namespace xello::gpu::metal4
