// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Private Objective-C++23 internal declarations shared ONLY across src/gpu/metal4/*.mm.
// NEVER include this header from include/xmetal/** or pure C++23 modules.

#pragma once

#include "xmetal/gpu/metal4/metal4_barrier_tracker.h"
#include "xmetal/gpu/metal4/metal4_context.h"
#include "xmetal/gpu/metal4/pipeline_cache.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xmetal::gpu::metal4 {

struct Metal4Context::Impl {
  bool initialized = false;
  Metal4ContextConfig config{};
  Metal4HardwareCapabilities capabilities{};

  id<MTLDevice> device = nil;
  id<MTL4CommandQueue> command_queue = nil;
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

  // 16 MiB shared constant/index staging ring partitioned into max_frames_in_flight equal slices.
  id<MTLBuffer> constant_ring_buffer = nil;
  std::uint8_t* constant_ring_cpu_base = nullptr;
  std::uint64_t constant_ring_gpu_base = 0U;
  std::size_t constant_ring_slot_size = 0U;
  std::size_t constant_ring_slot_offset = 0U;

  // Persistent residency set attached once to MTL4CommandQueue.
  id<MTLResidencySet> residency_set = nil;
  std::mutex residency_mutex;

  // Reusable MTL4ArgumentTables (vertex, fragment, compute) + MTLTextureViewPool.
  id<MTL4ArgumentTable> vertex_argument_table = nil;
  id<MTL4ArgumentTable> fragment_argument_table = nil;
  id<MTL4ArgumentTable> compute_argument_table = nil;
  id<MTLTextureViewPool> texture_view_pool = nil;
  std::uint32_t texture_view_pool_capacity = 0U;
  MTLResourceID texture_view_pool_base_id{};

  // Pre-allocated fallback 1x1 texture & argument-buffer-capable sampler (zero draw-time alloc).
  id<MTLTexture> fallback_texture = nil;
  MTLResourceID fallback_texture_view_id{};
  id<MTLSamplerState> default_sampler = nil;
  MTLResourceID default_sampler_id{};

  // Frame state.
  std::uint32_t current_frame_slot = 0U;
  bool frame_active = false;
  std::uint64_t frame_counter = 0U;

  // Programmatic MTLCaptureManager state.
  id<MTLCaptureScope> capture_scope = nil;
  bool capture_active = false;
  bool capture_triggered_for_current_frame = false;

  Metal4ContextStats stats{};

  bool AddResidentAllocation(id<MTLAllocation> allocation);
  void RemoveResidentAllocation(id<MTLAllocation> allocation);
  [[nodiscard]] id<MTL4CommandBuffer> ActiveCommandBuffer() const noexcept;
  [[nodiscard]] id<MTL4CommandAllocator> ActiveAllocator() const noexcept;
};

// Helper conversions & direct Metal 4.1 encoder barrier emission (implemented in
// metal4_barrier_tracker.mm).
[[nodiscard]] MTLStages ToMtlStages(GpuStage stages) noexcept;
[[nodiscard]] MTL4VisibilityOptions ToMtl4Visibility(BarrierVisibility visibility) noexcept;
void EmitBarrierOnEncoder(id<MTL4CommandEncoder> encoder, const BarrierRecord& record) noexcept;

// Internal Obj-C++23 lookup for PipelineCache (implemented in pipeline_cache.mm).
[[nodiscard]] id<MTLRenderPipelineState> LookupPipelineStateObject(
    const PipelineCache& cache, std::uint64_t pipeline_handle) noexcept;

}  // namespace xmetal::gpu::metal4
