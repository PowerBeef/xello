// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Private Objective-C++23 internal declarations shared ONLY across
// src/gpu/metal4/metal4_graphics_system.mm and src/gpu/metal4/metal4_gs_*.mm.
// NEVER include this header from include/xello/** or pure C++23 modules.

#pragma once

#include "xello/gpu/metal4/metal4_graphics_system.h"

#include "metal4_internal.h"
#include "xello/gpu/common/primitive_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/ucode/msl4_emitter.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xello::gpu::metal4 {

inline constexpr std::uint32_t k_min_rt_dim = 1U;
inline constexpr std::uint32_t k_max_rt_dim = 4096U;
inline constexpr std::size_t k_readback_row_alignment = 256U;

struct DualSourceBlendAnalysis {
  bool dual_source_rt0 = false;
  bool mrt_conflict = false;
};

struct VFetch0Layout {
  std::uint8_t fetch_slot = 0U;
  std::uint32_t stride_dwords = 0U;
  std::uint32_t offset_dwords = 0U;
  bool valid = false;
};

// D3D9-GAP-04: Canonical 64-bit Tier-A MTLDepthStencilState cache key. Fields that do not affect
// the resulting Metal state (Z func/write when Z is disabled, stencil fields when stencil is
// disabled, back-face fields when two-sided stencil is disabled) are normalized to zero so
// semantically identical register states share one MTLDepthStencilState.
[[nodiscard]] std::uint64_t BuildDepthStencilKey(const RbDepthControl& dc,
                                                 const RbStencilRefMask& front_rm,
                                                 const RbStencilRefMask& back_rm) noexcept;

[[nodiscard]] DualSourceBlendAnalysis AnalyzeDualSourceState(const RegisterFile& regs) noexcept;

void PackFetchConstants(const RegisterFile& regs,
                        ucode::XelloFetchConstantsLayout* out_layout) noexcept;

// D3D9-GAP-06: Computes the intersected PA_SC_SCREEN_SCISSOR & PA_SC_WINDOW_SCISSOR (shifted by
// PA_SC_WINDOW_OFFSET unless window_offset_disable is set), strictly clamped to [0, rt_w]x[0,
// rt_h].
[[nodiscard]] MTLScissorRect ComputeScissorRect(const RegisterFile& regs, std::uint32_t rt_width,
                                                std::uint32_t rt_height,
                                                bool* out_empty = nullptr) noexcept;

void PopulateSystemConstants(
    const RegisterFile& regs, std::int32_t base_vertex, std::uint32_t rt_width,
    std::uint32_t rt_height, bool half_pixel_offset_enable, ucode::XelloSystemConstantsLayout* out,
    FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) noexcept;

[[nodiscard]] bool IsDepthStencilActive(const RegisterFile& regs) noexcept;

[[nodiscard]] inline EdramModeOverride GetFastEdramModeOverride() noexcept {
  return GetConfiguredEdramModeOverride();
}

struct Metal4GraphicsSystem::Impl {
  Impl() = default;
  ~Impl();
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  Metal4GraphicsConfig config{};
  std::atomic<std::uint32_t> active_title_id{0U};
  xello::memory::Memory* memory = nullptr;
  std::atomic<bool> initialized{false};
  bool mmio_registered = false;

  Metal4Context context;
  Metal4BarrierTracker barrier_tracker;
  PipelineCache pipeline_cache;
  EdramManager edram_manager;
  EdramRovEngine edram_rov_engine;
  MeshPipelineManager mesh_pipeline_manager;
  TextureCache texture_cache;
  MetalFxPresenter metalfx_presenter;
  NeuralOpticalFlowEstimator neural_optical_flow;
  Metal4DisplayLink display_link;
  std::unique_ptr<CommandProcessor> command_processor;

  // Phase 8 & Sprint 12 presentation state (guarded by state_mutex).
  UpscalerMode upscaler_mode = UpscalerMode::kSpatial;
  bool frame_interpolation_enabled = false;
  bool neural_optical_flow_enabled = false;
  bool hdr_edr_enabled = true;
  std::uint32_t target_fps = 120U;
  std::uint32_t resolution_scale = 1U;
  std::uint32_t base_rt_width = 1280U;
  std::uint32_t base_rt_height = 720U;
  DisplayLayerConfig active_layer_config{};
  std::atomic<bool> presentation_layer_attached{false};

  // P0-6 zero-copy UMA readback mode state (guarded by state_mutex).
  bool has_explicit_readback_mode = false;
  ReadbackMode explicit_readback_mode = ReadbackMode::kAuto;

  // Protected render-thread / backend command execution mutex (guards OnDraw/OnSwap/Resize).
  mutable std::mutex render_mutex;

  // Offscreen display swapchain dimensions (`rt_width` x `rt_height`) and high-water-mark Xenos
  // eDRAM render canvas dimensions (`edram_rt_width` x `edram_rt_height`). Off-screen Xenos
  // render targets (e.g. 1024x1024 decal/shadow/fog atlases, 768x768 shadow maps) routinely exceed
  // a 1280x720 frontbuffer's height; growing the eDRAM canvas independently avoids clipping draws,
  // scissors, and resolves at y = 720 while preserving the display swapchain size.
  std::uint32_t rt_width = 1280U;
  std::uint32_t rt_height = 720U;
  std::uint32_t edram_rt_width = 1280U;
  std::uint32_t edram_rt_height = 720U;
  id<MTLTexture> color_texture = nil;
  EdramActivePassInfo active_edram_pass{};
  std::array<std::uint32_t, 4U> active_pass_color_bases{};
  std::uint32_t active_pass_depth_base = 0U;
  bool active_pass_depth_active = false;
  bool active_pass_is_rov = false;
  MsaaSamples active_pass_msaa = MsaaSamples::k1X;
  std::uint32_t active_pass_pitch_px = 1280U;
  std::uint32_t active_pass_edram_height = 720U;
  std::uint32_t active_pass_canvas_width = 1280U;
  std::uint32_t active_pass_canvas_height = 720U;
  std::vector<RovInPassSurfaceSpan> active_rov_written_spans;

  struct PendingColorClear {
    std::array<float, 4U> rgba = {0.0F, 0.0F, 0.0F, 0.0F};
    ColorRenderTargetFormat format = ColorRenderTargetFormat::k_8_8_8_8;
    std::uint32_t pitch_pixels = 0U;
    std::uint32_t height_pixels = 0U;
    MsaaSamples msaa_samples = MsaaSamples::k1X;
    bool already_in_rov = false;
  };
  struct PendingDepthClear {
    float depth = 1.0F;
    std::uint8_t stencil = 0U;
    std::uint32_t raw_word = 0U;
    DepthRenderTargetFormat format = DepthRenderTargetFormat::kD24S8;
    std::uint32_t pitch_pixels = 0U;
    std::uint32_t height_pixels = 0U;
    MsaaSamples msaa_samples = MsaaSamples::k1X;
    bool already_in_rov = false;
  };
  std::unordered_map<std::uint32_t, PendingColorClear> pending_color_clears;
  std::unordered_map<std::uint32_t, PendingDepthClear> pending_depth_clears;
  bool has_seen_guest_resolve = false;

  // Triple-buffered shared readback buffers (zero stall on OnSwap; coherent on ReadbackLastFrame).
  std::array<id<MTLBuffer>, Metal4Context::max_frames_in_flight> readback_buffers{};
  std::array<std::size_t, Metal4Context::max_frames_in_flight> readback_slot_bytes_per_row{};
  std::size_t readback_bytes_per_row = 0U;
  std::uint32_t readback_alloc_width = 0U;
  std::uint32_t readback_alloc_height = 0U;
  std::uint32_t last_readback_slot = 0U;
  std::uint64_t last_readback_fence = 0U;
  std::uint32_t last_readback_width = 0U;
  std::uint32_t last_readback_height = 0U;
  bool has_completed_readback = false;

  struct PresentSourceMeta {
    bool is_hdr = false;
    bool is_linear_sdr = false;
    bool is_pwl_gamma = false;
    bool has_pwl_dither_floor = false;
  };

  // D3D9-GAP-01: Reusable presentation & readback conversion textures (zero steady-state allocs).
  id<MTLTexture> readback_convert_tex = nil;
  id<MTLTexture> readback_bake_tex = nil;
  id<MTLTexture> readback_upscale_tex = nil;
  id<MTLTexture> msaa_resolve_tex = nil;
  id<MTLTexture> metalfx_upscale_tex = nil;
  id<MTLTexture> swizzle_bake_tex = nil;
  id<MTLTexture> frame_interp_tex = nil;
  id<MTLTexture> neutral_depth_tex = nil;
  id<MTLTexture> zero_motion_tex = nil;
  id<MTLTexture> last_presented_tex = nil;
  PresentSourceMeta last_presented_meta{};

  // S6-GPU-02 & S7-GPU-04: Triple-buffered permanently-resident 1x presentation snapshots +
  // triple-buffered VRR command allocators/buffers/fences/scratch textures guarded by short-hold
  // vrr_present_mutex (lock order: render_mutex -> vrr_present_mutex; HandleDisplayLinkUpdate NEVER
  // acquires render_mutex and NEVER blocks NSRunLoop.mainRunLoop!).
  static constexpr std::uint32_t k_present_snapshot_count = 3U;
  static constexpr std::uint32_t k_vrr_present_slots = 3U;
  mutable std::mutex vrr_present_mutex;
  std::array<id<MTLTexture>, k_present_snapshot_count> present_snapshot_tex{};
  std::array<PresentSourceMeta, k_present_snapshot_count> present_snapshot_meta{};
  std::array<std::uint64_t, k_present_snapshot_count> snapshot_ready_fence{};
  std::array<std::uint64_t, k_present_snapshot_count> snapshot_vrr_read_fence{};
  std::uint32_t present_snapshot_write_idx = 0U;
  std::uint32_t last_snapshot_slot = 0U;
  std::uint32_t pending_snapshot_slot = k_present_snapshot_count;
  std::uint64_t snapshot_generation = 0U;
  std::uint64_t last_presented_snapshot_gen = 0U;
  std::uint32_t stalled_vrr_ticks_on_same_gen = 0U;
  bool real_frame_pending_after_interp = false;
  bool interp_history_reset_needed = true;
  // Number of consecutive encodes since the last reset (MTL4FXFrameInterpolator with
  // requiresPrevColorTexture == NO needs 2 priming encodes: Frame 0 reset -> 1, Frame 1 prime -> 2,
  // Frame 2+ emits synthesized midpoints without duplicate-frame stutter).
  std::uint32_t interp_frames_since_reset = 0U;
  std::uint32_t last_interp_width = 0U;
  std::uint32_t last_interp_height = 0U;
  double last_vrr_guest_timestamp_s = 0.0;
  id<MTLTexture> last_snapshot_tex = nil;
  PresentSourceMeta last_snapshot_meta{};
  bool has_present_snapshot = false;
  id<MTLTexture> vrr_fallback_tex = nil;
  PresentSourceMeta vrr_fallback_meta{};
  std::array<id<MTLTexture>, k_vrr_present_slots> vrr_metalfx_upscale_tex{};
  std::array<id<MTLTexture>, k_vrr_present_slots> vrr_swizzle_bake_tex{};
  std::array<id<MTLTexture>, k_vrr_present_slots> vrr_frame_interp_tex{};
  id<MTLTexture> vrr_neutral_depth_tex = nil;
  id<MTLTexture> vrr_zero_motion_tex = nil;
  std::array<id<MTL4CommandAllocator>, k_vrr_present_slots> vrr_present_allocators{};
  std::array<id<MTL4CommandBuffer>, k_vrr_present_slots> vrr_present_cmd_bufs{};
  std::array<std::uint64_t, k_vrr_present_slots> vrr_present_fences{};
  std::uint32_t vrr_present_next_slot = 0U;
  std::atomic<std::uint64_t> vrr_ticks_skipped_busy{0U};

  // D3D9-GAP-01: Last resolved guest RAM color surfaces indexed by normalized physical base so
  // VdSwap(frontbuffer_ptr, w, h) without an explicit 6-dword SQ_TEX fetch constant still untiles
  // with the exact resolved format, tiling, pitch, endian, and RB-swap settings.
  struct ResolvedGuestSurfaceRecord {
    std::uint32_t phys_base = 0U;
    std::uint32_t width = 0U;
    std::uint32_t height = 0U;
    std::uint32_t pitch_pixels = 0U;
    ColorFormat format = ColorFormat::k_8_8_8_8;
    Endian endian = Endian::k8in32;
    bool tiled = true;
    bool swap_rb = false;
    bool src_is_pwl_gamma = false;
  };
  std::unordered_map<std::uint32_t, ResolvedGuestSurfaceRecord> last_resolved_surfaces;
  std::unordered_set<std::uint32_t> gpu_sampled_resolve_targets;
  std::uint32_t last_resolved_color_phys = 0U;

  // Pre-allocated Metal 4.1 descriptors & state objects (zero steady-state draw allocations!).
  MTLLogicalToPhysicalColorAttachmentMap* color_attachment_map = nil;
  MTLTextureDescriptor* rgb_vfetch_desc = nil;
  MTL4RenderPassDescriptor* msaa_resolve_pass_desc = nil;
  MTL4RenderPassDescriptor* attachmentless_memexport_rp_desc = nil;
  bool active_pass_is_attachmentless_memexport = false;
  NSUInteger rgb32f_buf_align = 16U;
  std::array<id<MTLBuffer>, Metal4Context::max_frames_in_flight> rgb_vfetch_overflow_buffers{};
  std::size_t rgb_vfetch_overflow_offset = 0U;
  std::unordered_map<std::uint64_t, id<MTLDepthStencilState>> depth_stencil_cache;

  // D3D9-GAP-09: Persistent shared hardware visibility buffer (512 x uint64_t = 4 KiB).
  // Slots [0..510] serve PM4_VIZ_QUERY; slot 511 serves PM4_EVENT_WRITE_ZPD / RB_SAMPLE_COUNT_CTL.
  static constexpr std::uint32_t k_visibility_slot_count = 512U;
  static constexpr std::uint32_t k_viz_query_slot_pool = 511U;
  static constexpr std::uint32_t k_zpd_visibility_slot = 511U;
  id<MTLBuffer> visibility_result_buffer = nil;
  std::uint64_t* visibility_result_cpu_ptr = nullptr;
  bool viz_query_active = false;
  std::uint32_t active_viz_query_slot = 0U;
  std::uint32_t next_viz_query_slot = 0U;
  std::uint32_t viz_slots_used_this_frame = 0U;
  bool zpd_counting_active = false;
  std::uint64_t zpd_running_sample_count = 0U;
  std::uint32_t draws_since_last_zpd = 0U;
  bool encoder_vis_mode_active = false;
  std::uint32_t encoder_vis_slot = 0U;

  // Active encoder & frame state.
  id<MTL4RenderCommandEncoder> active_render_encoder = nil;
  bool argument_tables_dirty = false;
  bool frame_cleared_color = false;
  bool frame_cleared_depth = false;
  bool frame_has_draws = false;
  bool frame_has_memexport = false;
  bool frame_has_gpu_memory_writes = false;
  std::uint64_t last_gpu_memory_write_fence = 0U;
  struct DeferredMemWriteEntry {
    std::uint32_t phys_addr = 0U;
    std::uint32_t word_offset = 0U;
    std::uint32_t word_count = 0U;
  };
  std::vector<DeferredMemWriteEntry> pending_deferred_mem_writes;
  std::vector<std::uint32_t> pending_deferred_mem_words;
  std::uint64_t last_deferred_mem_write_fence = 0U;
  bool color_dirty_for_readback = false;
  bool swapped_since_last_draw = false;
  float depth_bounds_min = 0.0F;
  float depth_bounds_max = 1.0F;
  bool depth_bounds_dirty = false;
  bool last_depth_bounds_enabled = false;
  TierADepthBiasParams last_depth_bias{};

  // Active shader & hot-path cached pipeline/constant state (minimizes per-draw CPU cost).
  std::uint64_t active_vs_hash = 0U;
  std::uint64_t active_ps_hash = 0U;
  bool active_vs_uses_memexport = false;
  bool active_ps_uses_memexport = false;
  bool active_vs_writes_point_size = false;
  ucode::MemExportEmitInfo active_vs_memexport_info{};
  ucode::MemExportEmitInfo active_ps_memexport_info{};
  std::array<std::optional<ucode::MemExportStreamDesc>, ucode::max_memexport_streams>
      memexport_overrides{};
  std::uint8_t active_ps_color_mask = 0x1U;
  std::uint32_t active_vs_texture_mask = 0U;
  std::uint32_t active_ps_texture_mask = 0U;
  std::uint32_t active_vs_rgb_vfetch_count = 0U;
  std::array<ucode::RgbVFetchBinding, ucode::max_vertex_fetch_slots>
      active_vs_rgb_vfetch_bindings{};
  bool active_ps_uses_kill = true;
  VFetch0Layout active_vs_vfetch0_layout{};
  std::unordered_map<std::uint64_t, bool> ps_uses_kill_by_hash;
  std::unordered_map<std::uint64_t, VFetch0Layout> vs_vfetch0_layout_by_hash;

  // Reusable scratch buffers for PrimitiveProcessor (zero steady-state heap churn).
  std::vector<std::uint32_t> converted_indices_scratch;
  std::vector<RectListSynthesisRecord> rect_records_scratch;

  // Sprint #13 P0-GPU-01: Dirty-page-tracked byte-swapped DMA index buffer cache.
  // Prevents big-endian retail DMA index buffers (k8in16/k8in32) and promoted 16-bit strip
  // buffers from exhausting the per-frame constant ring. Validated via Memory::DirtyTracker
  // (DirtyConsumer::kIndexBufferCache) + hardware FEAT_CRC32 for false-sharing elimination.
  struct DmaIndexCacheKey {
    std::uint32_t phys_addr = 0U;
    std::uint32_t byte_size = 0U;
    std::uint8_t index_type = 0U;
    std::uint8_t endian = 0U;
    std::uint8_t promote_strip = 0U;
    std::uint8_t reserved = 0U;

    [[nodiscard]] bool operator==(const DmaIndexCacheKey&) const noexcept = default;
  };

  struct DmaIndexCacheKeyHash {
    [[nodiscard]] std::size_t operator()(const DmaIndexCacheKey& k) const noexcept {
      std::uint64_t h = (static_cast<std::uint64_t>(k.phys_addr) << 32ULL) |
                        static_cast<std::uint64_t>(k.byte_size);
      const std::uint64_t meta = static_cast<std::uint64_t>(k.index_type) |
                                 (static_cast<std::uint64_t>(k.endian) << 8ULL) |
                                 (static_cast<std::uint64_t>(k.promote_strip) << 16ULL);
      h ^= meta * 0x9E3779B97F4A7C15ULL;
      h ^= h >> 30U;
      h *= 0xBF58476D1CE4E5B9ULL;
      h ^= h >> 27U;
      h *= 0x94D049BB133111EBULL;
      h ^= h >> 31U;
      return static_cast<std::size_t>(h);
    }
  };

  struct DmaIndexCacheEntry {
    id<MTLBuffer> buffer = nil;
    std::uint64_t gpu_address = 0U;
    std::size_t alloc_bytes = 0U;
    std::uint32_t first_page = 0U;
    std::uint32_t last_page = 0U;
    std::uint32_t hash_start = 0U;
    std::uint32_t hash_len = 0U;
    std::uint64_t validated_epoch_sum = 0U;
    std::uint32_t content_crc32 = 0U;
    std::uint64_t last_used_fence = 0U;
    std::uint64_t lru_seq = 0U;
    std::list<DmaIndexCacheKey>::iterator lru_it{};
  };

  static constexpr std::size_t k_dma_index_cache_max_bytes = 64ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t k_dma_index_cache_max_entries = 16384U;
  std::vector<std::uint32_t> index_page_epochs;
  std::unordered_map<DmaIndexCacheKey, DmaIndexCacheEntry, DmaIndexCacheKeyHash> dma_index_cache;
  // O(1) LRU order: front() = oldest (evict first), back() = most recently used.
  std::list<DmaIndexCacheKey> dma_index_lru;
  std::size_t dma_index_cache_bytes = 0U;
  std::uint64_t index_cache_lru_seq = 0U;

  // Sprint #16 Wave 1 Track 3: Dirty-page-tracked O(1) intrusive-LRU cache for 3-component RGB*
  // vertex fetch texture_buffer views (Metal 4.1 read-only MTLTextureViewPool). Eliminates
  // per-draw CPU byte-swapping, unbounded overflow buffer growth, and transient view pool
  // exhaustion on big-endian retail vertex streams via DirtyConsumer::kVertexBufferCache +
  // hardware FEAT_CRC32 false-sharing elimination + dynamic ring bypass hysteresis.
  struct RgbVFetchCacheKey {
    std::uint32_t phys_addr = 0U;
    std::uint32_t full_size_bytes = 0U;
    std::uint16_t pixel_format = 0U;
    std::uint8_t endian = 0U;
    std::uint8_t zero_copy = 0U;

    [[nodiscard]] bool operator==(const RgbVFetchCacheKey&) const noexcept = default;
  };

  struct RgbVFetchCacheKeyHash {
    [[nodiscard]] std::size_t operator()(const RgbVFetchCacheKey& k) const noexcept {
      std::uint64_t h = (static_cast<std::uint64_t>(k.phys_addr) << 32ULL) |
                        static_cast<std::uint64_t>(k.full_size_bytes);
      const std::uint64_t meta = static_cast<std::uint64_t>(k.pixel_format) |
                                 (static_cast<std::uint64_t>(k.endian) << 16ULL) |
                                 (static_cast<std::uint64_t>(k.zero_copy) << 24ULL);
      h ^= meta * 0x9E3779B97F4A7C15ULL;
      h ^= h >> 30U;
      h *= 0xBF58476D1CE4E5B9ULL;
      h ^= h >> 27U;
      h *= 0x94D049BB133111EBULL;
      h ^= h >> 31U;
      return static_cast<std::size_t>(h);
    }
  };

  struct RgbVFetchCacheEntry {
    id<MTLBuffer> buffer = nil;
    MTLResourceID view_id{};
    std::uint32_t view_slot = 0U;
    std::size_t alloc_bytes = 0U;
    std::uint32_t first_page = 0U;
    std::uint32_t last_page = 0U;
    std::uint32_t hash_len = 0U;
    std::uint64_t validated_epoch_sum = 0U;
    std::uint64_t validated_global_epoch = 0U;
    std::uint32_t content_crc32 = 0U;
    std::uint64_t last_used_fence = 0U;
    std::uint32_t consecutive_mutations = 0U;
    std::uint32_t clean_draws_while_bypassed = 0U;
    bool bypass_cache = false;
    std::list<RgbVFetchCacheKey>::iterator lru_it{};
  };

  static constexpr std::size_t k_rgb_vfetch_cache_max_bytes = 64ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t k_rgb_vfetch_cache_max_entry_bytes = 8ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t k_rgb_vfetch_cache_max_entries = 2048U;
  static constexpr std::uint32_t k_rgb_vfetch_persistent_view_headroom = 512U;
  static constexpr std::uint32_t k_rgb_vfetch_dynamic_demote_mutations = 3U;
  static constexpr std::uint32_t k_rgb_vfetch_dynamic_large_demote_mutations = 2U;
  static constexpr std::uint32_t k_rgb_vfetch_dynamic_promote_clean_draws = 8U;
  static constexpr std::uint32_t k_rgb_vfetch_window_promote_clean_draws = 4U;

  std::vector<std::uint64_t> rgb_vfetch_page_epochs;
  std::uint64_t rgb_vfetch_global_dirty_epoch = 0U;
  std::unordered_map<RgbVFetchCacheKey, RgbVFetchCacheEntry, RgbVFetchCacheKeyHash>
      rgb_vfetch_cache;
  // O(1) LRU order: front() = oldest (evict first), back() = most recently used.
  std::list<RgbVFetchCacheKey> rgb_vfetch_lru;
  std::size_t rgb_vfetch_cache_bytes = 0U;
  const void* rgb_vfetch_cache_pool_tag = nullptr;
  const xello::memory::Memory* rgb_vfetch_cache_memory_tag = nullptr;
  std::uint64_t rgb_vfetch_cache_hits = 0U;
  std::uint64_t rgb_vfetch_cache_misses = 0U;
  std::uint64_t rgb_vfetch_cache_evictions = 0U;
  std::uint64_t rgb_vfetch_cache_bypass_draws = 0U;

  bool state_force_rebind = true;
  bool pipeline_dirty = true;
  std::uint64_t last_seen_spec_gen = 0U;
  RenderPipelineKey last_pipeline_key{};
  std::uint64_t last_pipeline_handle = 0U;
  id<MTLRenderPipelineState> last_bound_pso = nil;
  RenderPipelineKey last_guest_mesh_key{};
  id<MTLRenderPipelineState> last_guest_mesh_pso = nil;
  RenderPipelineKey last_guest_tess_key{};
  bool last_guest_tess_is_line = false;
  id<MTLRenderPipelineState> last_guest_tess_pso = nil;
  id<MTLDepthStencilState> last_bound_dss = nil;
  std::uint64_t last_dss_key = ~0ULL;
  std::uint32_t last_stencil_refs = ~0U;

  std::int32_t cached_base_vertex = 0;
  bool cached_half_pixel_offset = true;
  FastClearRemapMode cached_fast_clear_remap = FastClearRemapMode::kNone;
  FastClearRemapMode cached_vp_fast_clear_remap = FastClearRemapMode::kNone;
  MTLViewport last_mtl_viewport{
      .originX = 0.0,
      .originY = 0.0,
      .width = 1280.0,
      .height = 720.0,
      .znear = 0.0,
      .zfar = 1.0,
  };
  std::uint64_t cached_sys_gpu_addr = 0U;
  std::uint64_t cached_vs_const_gpu_addr = 0U;
  std::uint64_t cached_ps_const_gpu_addr = 0U;
  std::uint64_t cached_fetch_gpu_addr = 0U;
  ucode::XelloSystemConstantsLayout cached_sys_layout{};
  ucode::XelloFetchConstantsLayout cached_fetch_layout{};

  // Per-draw constant, ROV OM, texture binding & dynamic render state deduplication caches.
  bool cached_sys_valid = false;
  bool cached_fetch_valid = false;
  bool cached_vs_const_valid = false;
  bool cached_ps_const_valid = false;
  std::array<std::uint32_t, vs_float4_const_count * 4U> cached_vs_const_words{};
  std::array<std::uint32_t, ps_float4_const_count * 4U> cached_ps_const_words{};

  ucode::XelloRovOmParamsLayout cached_rov_om_layout{};
  std::uint64_t cached_rov_om_gpu_addr = 0U;
  std::uint64_t cached_rov_om_edram_addr = 0U;
  std::uint64_t cached_rov_om_occ_addr = 0U;
  std::uint64_t cached_rov_om_frame_fence = 0U;
  const void* cached_rov_om_tbl_tag = nullptr;
  bool cached_rov_om_bound = false;

  std::array<std::uint64_t, ucode::max_texture_bindings> bound_vs_tex_ids{};
  std::array<std::uint64_t, ucode::max_sampler_bindings> bound_vs_smp_ids{};
  std::array<std::uint64_t, ucode::max_texture_bindings> bound_fs_tex_ids{};
  std::array<std::uint64_t, ucode::max_sampler_bindings> bound_fs_smp_ids{};
  std::uint64_t bound_tex_frame_fence = 0U;
  const void* bound_tex_tbl_tag = nullptr;

  std::array<std::uint64_t, ucode::max_vertex_fetch_slots> bound_vs_rgb_vfetch_ids{};
  std::uint64_t bound_rgb_vfetch_frame_fence = 0U;
  const void* bound_rgb_vfetch_tbl_tag = nullptr;

  MTLScissorRect last_mtl_scissor{.x = 0U, .y = 0U, .width = 0U, .height = 0U};
  MTLCullMode last_mtl_cull_mode = MTLCullModeNone;
  MTLWinding last_mtl_winding = MTLWindingClockwise;
  MTLTriangleFillMode last_mtl_fill_mode = MTLTriangleFillModeFill;
  MTLDepthClipMode last_mtl_depth_clip_mode = MTLDepthClipModeClip;
  std::array<float, 4U> last_mtl_blend_color{0.0F, 0.0F, 0.0F, 0.0F};
  bool dynamic_render_state_cached = false;

  // Display mode, swap & VBlank state.
  mutable std::mutex state_mutex;
  DisplayMode display_mode{};
  SwapEventInfo last_swap_info{};
  SwapSurfaceInfo last_swap_surface_info{};
  std::atomic<std::uint64_t> swap_count{0U};
  std::atomic<std::uint64_t> vblank_count{0U};
  std::atomic<bool> vblank_int_status_pending{false};
  std::uint32_t gpu_write_back_ptr = 0U;

  mutable std::mutex callback_mutex;
  VBlankCallback interrupt_callback;
  FramePresentCallback present_callback;

  mutable std::mutex vblank_mutex;
  std::atomic<bool> vblank_stop_requested{false};
  bool vblank_running = false;
  std::thread vblank_thread;

  // Counters.
  std::atomic<std::uint64_t> draws_executed{0U};
  std::atomic<std::uint64_t> indexed_draws_zero_copy{0U};
  std::atomic<std::uint64_t> indexed_draws_staged{0U};
  std::atomic<std::uint64_t> non_indexed_draws{0U};
  std::atomic<std::uint64_t> converted_primitive_draws{0U};
  std::atomic<std::uint64_t> rgb_vfetch_views_stamped{0U};
  std::atomic<std::uint64_t> resolves_executed{0U};
  std::atomic<std::uint64_t> swaps_committed{0U};
  std::atomic<std::uint64_t> memory_writes{0U};
  std::atomic<std::uint64_t> event_writes{0U};
  std::atomic<std::uint64_t> viz_queries_resolved{0U};
  std::atomic<std::uint64_t> zpd_events_resolved{0U};
  std::atomic<std::uint64_t> zpd_zero_draw_skips{0U};
  std::atomic<std::uint64_t> front_and_back_culled_draws{0U};
  std::atomic<std::uint64_t> strip_index_promotions{0U};
  std::atomic<std::uint64_t> constant_ring_flushes{0U};
  std::atomic<std::uint64_t> constant_ring_drops{0U};
  std::atomic<std::uint64_t> index_cache_hits{0U};
  std::atomic<std::uint64_t> index_cache_misses{0U};
  std::atomic<std::uint64_t> shader_loads{0U};
  std::atomic<std::uint64_t> tier_a_passes{0U};
  std::atomic<std::uint64_t> tier_b_passes{0U};
  std::atomic<std::uint64_t> tier_escalations{0U};
  std::atomic<std::uint64_t> tier_deescalations{0U};
  std::atomic<std::uint64_t> mesh_shader_draws{0U};
  std::atomic<std::uint64_t> guest_mesh_shader_draws{0U};
  std::atomic<std::uint64_t> tess_draws{0U};
  std::atomic<std::uint64_t> frontbuffer_swaps_presented{0U};
  std::atomic<std::uint64_t> memexport_draws{0U};
  std::atomic<std::uint64_t> memexport_barriers{0U};
  std::atomic<std::uint64_t> memexport_shared_events{0U};
  std::atomic<std::uint64_t> readback_fast_resolves{0U};
  std::atomic<std::uint64_t> readback_full_resolves{0U};
  std::atomic<std::uint64_t> readback_skipped_resolves{0U};

  static constexpr std::uint32_t k_max_auto_edram_dim = 2560U;

  // Core lifecycle, state, visibility & deferred memory (metal4_graphics_system.mm)
  [[nodiscard]] ReadbackMode ConfiguredReadbackMode() const noexcept;

  [[nodiscard]] ReadbackMode EffectiveReadbackMode() const noexcept;

  void SyncTierPolicyStatsLocked() noexcept;

  bool AllocateRenderTargetsLocked(std::uint32_t width, std::uint32_t height);

  id<MTLDepthStencilState> GetOrCreateDepthStencilStateLocked(const RbDepthControl& dc,
                                                              const RbStencilRefMask& front_rm,
                                                              const RbStencilRefMask& back_rm);

  void EndRenderEncoderLocked();

  void SyncVisibilityResultModeLocked(const RegisterFile& regs) noexcept;

  void RecordDrawForZpdLocked(const RegisterFile& regs) noexcept;

  void HarvestCompletedZpdSlotLocked() noexcept;

  void NotifyGpuMemoryWriteLocked(std::uint32_t phys_addr, std::uint32_t byte_len) noexcept;

  void MarkMemExportDirtyPagesLocked() noexcept;

  bool EnsureFrameActiveLocked();

  bool EncodeDeferredMemoryWritesLocked(id<MTL4CommandBuffer> cmd_buf);

  void StartVBlankThread();

  void StopVBlankThread() noexcept;

  void VBlankThreadMain();

  // Constants, bindings, dynamic render state & pipeline keys (metal4_gs_constants.mm)
  [[nodiscard]] std::uint8_t EffectivePassColorMaskLocked(const RegisterFile& regs) const noexcept;

  void PopulateMemExportStreamsLocked(const RegisterFile& regs,
                                      ucode::XelloFetchConstantsLayout* out_layout) noexcept;

  bool UploadRovOmParamsLocked(const RegisterFile& regs);

  void BindTexturesBeforeRenderPassLocked(const RegisterFile& regs, bool also_bind_compute = false);

  [[nodiscard]] bool NeedsDynamicRgbVFetchRebindLocked(const RegisterFile& regs) const noexcept;

  void BindRgbVFetchTextureBuffersLocked(const RegisterFile& regs,
                                         const DrawCallInfo* draw_info = nullptr,
                                         bool also_bind_compute = false);

  void ClearRgbVFetchCacheLocked(bool retire_resources = true);

  void ApplyDynamicRenderStateLocked(
      const RegisterFile& regs, std::uint32_t dirty_flags,
      FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone);

  bool UploadDirtyConstantsLocked(const RegisterFile& regs, std::uint32_t dirty_flags,
                                  std::int32_t base_vertex,
                                  FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone);

  // Helper shared by OnDraw and TryDispatchMeshOrTessDrawLocked so vertex and mesh draws build
  // identical RenderPipelineKey state (alpha-to-coverage, param_gen, verbatim RB_COLOR_MASK).
  [[nodiscard]] RenderPipelineKey BuildRenderPipelineKeyLocked(
      const RegisterFile& regs, bool raster_enabled, bool rov_mode,
      bool ps_point_sprite_coord_input = false) const noexcept;

  // Draw dispatch, DMA index cache & mesh/tessellation (metal4_gs_draw_dispatch.mm)
  // Sprint #13 P0-GPU-01: Flush the active frame slot and cleanly restore render encoder, textures,
  // PSO (re-validating rov_edram_mode / rasterization_enabled / depth_only_pass against the new
  // pass), constant banks, dynamic state, and visibility mode after constant ring exhaustion.
  bool FlushAndRestoreOnDrawStateLocked(RegisterFile& regs, const DrawCallInfo& info,
                                        bool pure_vs_memexport, bool raster_enabled,
                                        EdramMode edram_mode);

  // Sprint #13 P0-GPU-01: Dirty-page-tracked byte-swapped DMA index buffer cache lookup/upload.
  // Returns a resident GPU address valid for the active command buffer, or 0 if uncacheable
  // (caller falls back to constant-ring staging with flush-and-retry).
  [[nodiscard]] std::uint64_t ResolveCachedDmaIndexBufferLocked(const DrawCallInfo& info,
                                                                bool is_u32,
                                                                bool promote_u16_strip_to_u32,
                                                                std::size_t out_bytes);

  void ClearDmaIndexCacheLocked();

  // D3D9-GAP-07: Executes the guest's translated VS (`xenos_vs_mesh_main`) and guest's translated
  // PS (`active_ps_hash`) on an MTL4MeshRenderPipelineDescriptor for kRectangleList, kQuadList,
  // and sized kPointList draws (preserving all 16 interpolators, arbitrary vfetch strides,
  // textures, alpha test, stencil, blend state, IndexSource::kImmediate, and Tier-B ROV!).
  bool TryDispatchGuestMeshDrawLocked(const DrawCallInfo& info, RegisterFile& regs, bool is_quad,
                                      bool is_point, const std::array<float, 2U>& pt_size,
                                      bool reset_enabled, std::uint32_t reset_index);

  // Sprint #11: Helper populating XelloTessDrawParamsLayout + optional staged immediate buffer for
  // guest domain-shader tessellation (graphics MTL4MeshRenderPipelineDescriptor & compute
  // memexport).
  bool BuildGuestTessDrawParamsLocked(const DrawCallInfo& info, TessellationMode tess_mode,
                                      float eff_min, float eff_max, std::uint32_t patch_count,
                                      ucode::XelloTessDrawParamsLayout* out_params,
                                      std::uint64_t* out_imm_gpu_addr);

  // Sprint #11: Executes the guest's translated domain VS (`xenos_domain_eval` via
  // `xenos_tess_object_main` + `xenos_tess_{tri,line}_mesh_main`) and guest's translated PS
  // (all 16 StageInOut interpolators, Tier-A and Tier-B ROV) on MTL4MeshRenderPipelineDescriptor.
  bool TryDispatchGuestTessMeshDrawLocked(const DrawCallInfo& info, RegisterFile& regs,
                                          TessellationMode tess_mode, float eff_min, float eff_max,
                                          std::uint32_t patch_count);

  // Sprint #11: Executes the guest's translated domain VS (`xenos_domain_eval`) inside a 2D
  // MTL4ComputeCommandEncoder kernel (`xenos_tess_memexport_main`) for EdramMode::kNop
  // tessellation + memexport draws (supporting Discrete, Continuous, and Adaptive guest factors).
  bool TryDispatchGuestTessComputeDrawLocked(const DrawCallInfo& info, RegisterFile& regs,
                                             TessellationMode tess_mode, float eff_min,
                                             float eff_max, std::uint32_t patch_count);

  bool TryDispatchMeshOrTessDrawLocked(const DrawCallInfo& info, RegisterFile& regs);

  // eDRAM pass lifecycle, Two-Tier ROV & resolve (metal4_gs_resolve_readback.mm)
  EdramTierDecision BeginEdramPassTierLocked(const EdramPassDesc& pass_desc) noexcept;

  void ExpandEdramCanvasLocked(std::uint32_t target_w, std::uint32_t target_h);

  void MaybeGrowEdramCanvasForDrawLocked(const RegisterFile& regs);

  void MaybeGrowEdramCanvasForResolveLocked(const ResolveInfo& info);

  bool RenderPassConfigMatchesActive(
      const RegisterFile& regs,
      FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) const noexcept;

  // Updates active ROV encoder surface tracking & EdramTileTracker in-place when continuing an
  // open attachmentless Tier-B ROV encoder across surface/depth/color-mask/pitch changes.
  void UpdateContinuedRovEncoderStateLocked(
      const RegisterFile& regs, FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone);

  // Opens a lightweight attachmentless Metal 4.1 render encoder for pure vertex-only memexport
  // draws (EdramMode::kNop or RB_COLOR_MASK == 0 && !IsDepthStencilActive) so they execute without
  // touching EdramManager, poisoning EdramTileTracker, or consuming pending eDRAM clears.
  bool EnsureAttachmentlessMemexportEncoderLocked();

  bool EnsureRenderEncoderLocked(const RegisterFile& regs, bool force_tier_a = false,
                                 FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone,
                                 const DrawCallInfo* draw_info = nullptr);

  // Reopens a persistent Tier-A render pass with MTLLoadActionLoad so an on-chip Tile Shader color
  // resolve can execute even if active_render_encoder was previously closed (e.g. by a depth
  // resolve, mid-frame texture upload, or constant-ring flush).
  bool ReopenTierARenderEncoderForResolveLocked(const ResolveInfo& info);

  // Swap, frontbuffer resolve, MetalFX 4.1 & ProMotion VRR presentation (metal4_gs_vrr_present.mm)
  bool EnsureReadbackBufferForSlotLocked(std::uint32_t slot, std::uint32_t width,
                                         std::uint32_t height, std::size_t* out_bpr);

  id<MTLTexture> EnsurePrivate2DTextureLocked(__strong id<MTLTexture>& cache_slot,
                                              std::uint32_t width, std::uint32_t height,
                                              MTLPixelFormat format, MTLTextureUsage usage,
                                              NSString* label);

  id<MTLTexture> ResolveMsaaTo1xLocked(id<MTLTexture> src_msaa, id<MTL4CommandBuffer> cmd_buf);

  bool HasGuestNonZeroFrontbufferDataLocked(std::uint32_t phys_addr, std::uint32_t width,
                                            std::uint32_t height) const noexcept;

  // D3D9-GAP-01: Resolves the guest frontbuffer surface (from SwapSurfaceInfo fetch constant,
  // last OnResolve guest surface record, or direct guest RAM surface) via TextureCache into an
  // MTLTexture, falling back cleanly to active Tier-A RT0 when no guest surface exists.
  ResolvedFrontbufferTexture ResolveSwapSourceTextureLocked(const SwapSurfaceInfo* swap_surface,
                                                            id<MTL4CommandBuffer> cmd_buf,
                                                            bool* out_used_frontbuffer);

  void SyncLayerDrawableSize(std::uint32_t override_base_w = 0U,
                             std::uint32_t override_base_h = 0U);

  id<MTLTexture> EnsureClearedDepth32FloatLocked(id<MTL4CommandBuffer> cmd_buf,
                                                 __strong id<MTLTexture>& depth_slot,
                                                 std::uint32_t width, std::uint32_t height,
                                                 Metal4BarrierTracker& tracker);

  id<MTLTexture> EnsureClearedZeroMotionLocked(id<MTL4CommandBuffer> cmd_buf,
                                               __strong id<MTLTexture>& motion_slot,
                                               std::uint32_t width, std::uint32_t height,
                                               Metal4BarrierTracker& tracker);

  void EnsureNeuralOpticalFlowInitialized();

  id<MTLTexture> UpscaleSourceTextureLocked(
      id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x, PresentSourceMeta& eff_meta,
      std::uint32_t scale_w, std::uint32_t scale_h, bool edr_output, Metal4BarrierTracker& tracker,
      __strong id<MTLTexture>& bake_tex_slot, __strong id<MTLTexture>& upscale_tex_slot,
      UpscalerMode upscaler_mode_override = UpscalerMode::kSpatial,
      bool use_neural_temporal = false, __strong id<MTLTexture>* depth_tex_slot = nullptr,
      NeuralOpticalFlowEncodeResult* out_flow_result = nullptr);

  bool EncodePresentToDrawableLocked(
      id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x, PresentSourceMeta src_meta,
      id<CAMetalDrawable> drawable, Metal4BarrierTracker& tracker,
      __strong id<MTLTexture>& bake_tex_slot, __strong id<MTLTexture>& upscale_tex_slot,
      __strong id<MTLTexture>& interp_tex_slot, __strong id<MTLTexture>& depth_tex_slot,
      __strong id<MTLTexture>& zero_motion_slot, bool is_new_guest_frame = true,
      float frame_delta_time_s = 1.0F / 30.0F, bool is_paused = false);

  void SnapshotFrontbufferForVrrLocked(id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x,
                                       PresentSourceMeta src_meta, bool used_frontbuffer);

  void HandleDisplayLinkUpdate(const DisplayLinkUpdate& update);

  std::uint64_t FlushAndPresentLocked(const SwapSurfaceInfo* swap_surface, bool perform_readback,
                                      bool wait_for_gpu);

  std::uint64_t FlushFrameLocked(bool perform_readback, bool wait_for_gpu);
};

}  // namespace xello::gpu::metal4
