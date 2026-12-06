// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Private Objective-C++23 internal declarations shared ONLY across src/gpu/metal4/*.mm.
// NEVER include this header from include/xello/** or pure C++23 modules.

#pragma once

#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace xello::gpu::metal4 {

class EdramManager;
class Metal4DisplayLink;
class TextureCache;
struct EdramColorResolveRequest;
struct TierADepthBiasParams;

struct Metal4Context::Impl {
  bool initialized = false;
  Metal4ContextConfig config{};
  Metal4HardwareCapabilities capabilities{};

  id<MTLDevice> device = nil;
  id<MTL4CommandQueue> command_queue = nil;
  // Serializes concurrent MTL4CommandQueue submissions & event signals across the CP thread and
  // main-thread VRR DisplayLink callbacks (short-hold ONLY; never held across CPU waits).
  mutable std::mutex queue_submit_mutex;
  std::array<id<MTL4CommandAllocator>, Metal4Context::max_frames_in_flight> allocators{};
  std::array<id<MTL4CommandBuffer>, Metal4Context::max_frames_in_flight> command_buffers{};
  std::array<std::uint64_t, Metal4Context::max_frames_in_flight> slot_fences{};

  id<MTLSharedEvent> shared_event = nil;
  std::atomic<std::uint64_t> next_fence_value{1U};
  std::atomic<std::uint64_t> last_submitted_fence{0U};

  // Zero-copy 512 MiB UMA guest physical RAM buffer (permanently RW, StorageModeShared|Untracked).
  id<MTLBuffer> guest_ram_buffer = nil;
  std::uint64_t guest_ram_gpu_address = 0U;
  std::size_t guest_ram_size_bytes = 0U;
  void* guest_ram_cpu_ptr = nullptr;

  // Shared constant/index staging ring (default 64 MiB) partitioned into max_frames_in_flight
  // equal slices.
  id<MTLBuffer> constant_ring_buffer = nil;
  std::uint8_t* constant_ring_cpu_base = nullptr;
  std::uint64_t constant_ring_gpu_base = 0U;
  std::size_t constant_ring_slot_size = 0U;
  std::size_t constant_ring_slot_offset = 0U;

  // Persistent residency set attached once to MTL4CommandQueue.
  id<MTLResidencySet> residency_set = nil;
  std::mutex residency_mutex;
  std::atomic<bool> residency_dirty{false};

  // Fence-tagged deferred retirement queue: guarantees GPU allocations, persistent
  // MTLTextureViewPool slots, and Obj-C GPU objects (MTL4FX scalers, PSOs) are never
  // removed from residency, recycled, or destroyed while referenced by in-flight GPU work.
  struct DeferredRetirementEntry {
    std::uint64_t retire_fence = 0U;
    id<MTLAllocation> allocation = nil;
    id object = nil;
    std::uint32_t persistent_view_slot = 0U;
    bool retire_after_active_frame = false;
  };
  mutable std::mutex retirement_mutex;
  std::vector<DeferredRetirementEntry> deferred_retirements;

  // Reusable MTL4ArgumentTables (vertex, fragment, compute, tile) + MTLTextureViewPool.
  id<MTL4ArgumentTable> vertex_argument_table = nil;
  id<MTL4ArgumentTable> fragment_argument_table = nil;
  id<MTL4ArgumentTable> compute_argument_table = nil;
  id<MTL4ArgumentTable> tile_argument_table = nil;
  id<MTLTextureViewPool> texture_view_pool = nil;
  std::uint32_t texture_view_pool_capacity = 0U;
  MTLResourceID texture_view_pool_base_id{};

  // Partitioned MTLTextureViewPool allocation (zero CPU-GPU races across triple-buffered frames):
  //   Slot 0                                      : immutable fallback 1x1 texture
  //   [persistent_view_base .. transient_view_base): persistent TextureCache/EdramManager views
  //   [transient_view_base .. capacity)           : 3x per-frame transient view slices (RGB vfetch,
  //                                                 dynamic minLOD/swizzle overrides)
  mutable std::mutex view_pool_mutex;
  std::uint32_t persistent_view_base = 1U;
  std::uint32_t persistent_view_limit = 1U;
  std::uint32_t persistent_view_next = 1U;
  std::vector<std::uint32_t> persistent_view_free_list;
  std::uint32_t transient_view_base = 1U;
  std::uint32_t transient_view_slot_capacity = 0U;
  std::uint32_t transient_view_slot_offset = 0U;

  // Pre-allocated fallback 1x1 texture & argument-buffer-capable sampler (zero draw-time alloc).
  id<MTLTexture> fallback_texture = nil;
  MTLResourceID fallback_texture_view_id{};
  id<MTLSamplerState> default_sampler = nil;
  MTLResourceID default_sampler_id{};

  // Frame state.
  std::atomic<std::uint32_t> current_frame_slot{0U};
  std::atomic<bool> frame_active{false};
  std::uint64_t frame_counter = 0U;

  // Programmatic MTLCaptureManager state.
  id<MTLCaptureScope> capture_scope = nil;
  bool capture_active = false;
  bool capture_triggered_for_current_frame = false;

  // Thread-safe atomic counters (safe to read concurrently from UI telemetry / const methods).
  std::atomic<std::uint64_t> stat_frames_begun{0U};
  std::atomic<std::uint64_t> stat_command_buffers_committed{0U};
  std::atomic<std::uint64_t> stat_allocator_resets{0U};
  std::atomic<std::uint64_t> stat_fence_signals{0U};
  mutable std::atomic<std::uint64_t> stat_fence_waits{0U};
  std::atomic<std::uint64_t> stat_constant_ring_allocations{0U};
  std::atomic<std::uint64_t> stat_constant_ring_bytes_written{0U};
  std::atomic<std::uint64_t> stat_resident_allocations{0U};
  std::atomic<std::uint64_t> stat_gputrace_captures_completed{0U};
  std::atomic<std::uint64_t> stat_deferred_retirements_queued{0U};
  std::atomic<std::uint64_t> stat_deferred_retirements_completed{0U};

  [[nodiscard]] std::uint64_t CompletedFenceValueFast() const noexcept;
  [[nodiscard]] std::uint64_t EffectiveRetirementFence(
      std::uint64_t last_used_fence = 0U) const noexcept;

  bool AddResidentAllocation(id<MTLAllocation> allocation);
  void RemoveResidentAllocation(id<MTLAllocation> allocation);
  void RetireAllocation(id<MTLAllocation> allocation, std::uint64_t last_used_fence = 0U);
  void RetirePersistentViewSlot(std::uint32_t slot, std::uint64_t last_used_fence = 0U);
  void RetireObject(id object, std::uint64_t last_used_fence = 0U);
  void FlushResidencySetIfDirty();
  std::size_t DrainDeferredRetirements(std::uint64_t completed_fence, bool force_all = false);

  // Queue-serialized helpers (must be called WITHOUT holding queue_submit_mutex except
  // SignalFenceLocked which requires queue_submit_mutex to already be held).
  [[nodiscard]] std::uint64_t SignalFenceLocked();
  void WaitForFenceOnQueue(std::uint64_t fence_value);
  void AddQueueResidencySet(id<MTLResidencySet> set);
  void RemoveQueueResidencySet(id<MTLResidencySet> set);

  [[nodiscard]] id<MTL4CommandBuffer> ActiveCommandBuffer() const noexcept;
  [[nodiscard]] id<MTL4CommandAllocator> ActiveAllocator() const noexcept;

  // Persistent view pool slot allocator (must only be freed via fence-tagged retirement).
  [[nodiscard]] std::uint32_t AllocatePersistentViewSlot();
  void FreePersistentViewSlot(std::uint32_t slot);
  [[nodiscard]] std::uint32_t PersistentViewSlotCapacity() const noexcept;
  [[nodiscard]] std::uint32_t ActivePersistentViewSlotCount() const noexcept;
  [[nodiscard]] std::uint32_t FreePersistentViewSlotCount() const noexcept;

  // Per-frame transient view pool bump allocator (auto-reset after frame slot fence retires).
  [[nodiscard]] std::uint32_t AllocateTransientViewSlot() noexcept;
  [[nodiscard]] std::uint32_t TransientViewSlotsRemaining() const noexcept;
};

// Shared Metal 4.1 compile options (MTLLanguageVersion4_1, MTLMathModeSafe, preserveInvariance).
[[nodiscard]] MTLCompileOptions* MakeMsl41CompileOptions();

// Loads a built-in Xello shader library from XelloShaders.metallib (when bundled) or compiles
// the corresponding .metal source file live via MTL4Compiler (for headless CLI / unit tests).
[[nodiscard]] id<MTLLibrary> LoadBuiltinMetalLibrary(id<MTLDevice> device,
                                                     id<MTL4Compiler> compiler,
                                                     std::string_view relative_metal_path,
                                                     NSArray<NSString*>* required_functions,
                                                     std::string* error_out = nullptr);

// Canonical Xenos eDRAM color format -> Metal pixel format & Apple Silicon Programmable Blending.
[[nodiscard]] MTLPixelFormat MapXenosColorRenderTargetFormat(ColorRenderTargetFormat fmt) noexcept;
[[nodiscard]] ucode::EdramBlendMode MapXenosColorFormatToEdramBlendMode(
    ColorRenderTargetFormat fmt) noexcept;

// Helper conversions & direct Metal 4.1 encoder barrier emission (metal4_barrier_tracker.mm).
[[nodiscard]] MTLStages ToMtlStages(GpuStage stages) noexcept;
[[nodiscard]] MTL4VisibilityOptions ToMtl4Visibility(BarrierVisibility visibility) noexcept;
void EmitBarrierOnEncoder(id<MTL4CommandEncoder> encoder, const BarrierRecord& record) noexcept;
std::size_t EmitReadBarriersOnEncoder(id<MTL4CommandEncoder> encoder,
                                      Metal4BarrierTracker* barrier_tracker, ResourceDomain domain,
                                      GpuStage consumer_stage, bool aliased_read = false,
                                      bool* out_requires_encoder_split = nullptr) noexcept;

// Internal Obj-C++23 lookup for PipelineCache (pipeline_cache.mm).
[[nodiscard]] id<MTLRenderPipelineState> LookupPipelineStateObject(
    const PipelineCache& cache, std::uint64_t pipeline_handle) noexcept;
[[nodiscard]] id<MTLComputePipelineState> LookupComputePipelineStateObject(
    const PipelineCache& cache, std::uint64_t compute_handle) noexcept;

struct CachedShaderFastInfo {
  std::uint64_t ucode_hash = 0U;
  std::uint32_t texture_slot_mask = 0U;
  std::uint8_t color_target_mask = 0x1U;
  bool uses_memexport = false;
  bool writes_point_size = false;
  ucode::MemExportEmitInfo memexport_info{};
  std::uint32_t rgb_vfetch_count = 0U;
  std::array<ucode::RgbVFetchBinding, ucode::max_vertex_fetch_slots> rgb_vfetch_bindings{};
};

[[nodiscard]] bool TryLookupWarmShaderInternal(PipelineCache& cache,
                                               std::span<const std::uint32_t> ucode_words,
                                               ShaderType type,
                                               CachedShaderFastInfo* out_info) noexcept;

struct ResolvedGuestFragmentFunction {
  id<MTLLibrary> library = nil;
  std::array<char, 64U> entry_point_name{};
  std::uint16_t interpolator_mask = 0U;
  bool valid = false;
};

[[nodiscard]] ResolvedGuestFragmentFunction LookupGuestFragmentFunctionInternal(
    PipelineCache& cache, std::uint64_t ps_hash, bool param_gen_enable = false,
    std::uint8_t param_gen_pos = 0U, std::uint16_t interpolator_flat_mask = 0U,
    std::uint16_t interpolator_centroid_mask = 0U);

// Internal Obj-C++23 helpers for EdramManager (edram_manager.mm).
[[nodiscard]] MTL4RenderPassDescriptor* GetEdramRenderPassDescriptor(
    const EdramManager& mgr) noexcept;
[[nodiscard]] id<MTLTexture> GetEdramActiveColorTexture(const EdramManager& mgr,
                                                        std::uint32_t rt_index) noexcept;
[[nodiscard]] id<MTLTexture> GetEdramActiveDepthTexture(const EdramManager& mgr) noexcept;
[[nodiscard]] bool DispatchEdramTileColorResolve(EdramManager& mgr,
                                                 id<MTL4RenderCommandEncoder> render_enc,
                                                 const EdramColorResolveRequest& request,
                                                 Metal4BarrierTracker* barrier_tracker);
void ApplyEdramDepthBounds(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                           float min_bound, float max_bound) noexcept;
void ApplyEdramDepthBias(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                         const TierADepthBiasParams& bias) noexcept;

// Internal Obj-C++23 helpers for TextureCache (texture_cache.mm).
struct BoundTextureHandle {
  MTLResourceID texture_id{};
  MTLResourceID sampler_id{};
  bool valid = false;
  bool was_uploaded = false;
};

[[nodiscard]] BoundTextureHandle ResolveTextureBindingInternal(
    TextureCache& cache, const TextureFetchConstant& tfc,
    id<MTL4ComputeCommandEncoder> compute_encoder, Metal4BarrierTracker* barrier_tracker,
    std::uint64_t current_fence, bool* out_needs_compute_encoder = nullptr);

// D3D9-GAP-01: Resolves & GPU-untiles a guest VdSwap frontbuffer surface from zero-copy
// guestRAMBuffer into a 2D MTLTexture (with tfc.swizzle() applied when non-identity).
struct ResolvedFrontbufferTexture {
  id<MTLTexture> texture = nil;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  bool is_hdr = false;
  bool is_linear_sdr = false;
  bool is_pwl_gamma = false;
  bool has_pwl_dither_floor = false;
  bool valid = false;
};

[[nodiscard]] ResolvedFrontbufferTexture ResolveFrontbufferTextureInternal(
    TextureCache& cache, const TextureFetchConstant& tfc, id<MTL4CommandBuffer> command_buffer,
    Metal4BarrierTracker* barrier_tracker, std::uint64_t current_fence);

// D3D9-GAP-01: Acquires the next CAMetalDrawable from an attached CAMetalLayer.
[[nodiscard]] id<CAMetalDrawable> AcquireNextDrawableInternal(
    Metal4DisplayLink& display_link, double* out_target_presentation_ts = nullptr);
void StopDisplayLinkRunLoopInternal(Metal4DisplayLink& display_link);

}  // namespace xello::gpu::metal4
