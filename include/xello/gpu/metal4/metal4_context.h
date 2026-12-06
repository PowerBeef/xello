// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::gpu::metal4 {

// Pure C++23 hardware capability probe result (zero Metal/Obj-C headers exposed).
struct Metal4HardwareCapabilities {
  bool has_device = false;
  bool supports_apple9 = false;
  bool supports_apple10 = false;
  bool supports_apple11 = false;
  bool supports_metal4 = false;
  bool supports_metalfx4 = false;
  bool supports_bc_compression = false;
  std::uint64_t recommended_max_working_set_bytes = 0U;
  std::string device_name;

  [[nodiscard]] bool MeetsMinimumFloor() const noexcept {
    return has_device && supports_apple9 && supports_metal4;
  }
};

// Configuration for Metal4Context initialization.
struct Metal4ContextConfig {
  // Total size of the shared constant/index staging ring buffer (divided across frames-in-flight).
  // Sprint #13 P0-GPU-01: 64 MiB total (~21.33 MiB per frame slot) prevents mid-frame ring
  // exhaustion on heavy retail frames with thousands of draw calls.
  std::size_t constant_ring_bytes = 64ULL * 1024ULL * 1024ULL;
  // Number of lightweight texture descriptor slots in MTLTextureViewPool.
  // Default 16,384: slot 0 fallback + 8,192 persistent + 3 x 2,730 per-frame transient slots.
  std::uint32_t texture_view_pool_capacity = 16384U;
  // Maximum buffer/texture/sampler binding counts in MTL4ArgumentTable.
  std::uint32_t max_buffer_bindings = 31U;
  std::uint32_t max_texture_bindings = 128U;
  std::uint32_t max_sampler_bindings = 16U;
  // Optional frame index to capture into a .gputrace document via MTLCaptureManager.
  std::optional<std::uint64_t> capture_frame;
  std::filesystem::path capture_output_path;
};

// Sub-allocation returned from the shared constant ring buffer (zero Obj-C heap churn).
struct ConstantRingSlice {
  void* cpu_ptr = nullptr;
  std::uint64_t gpu_address = 0U;
  std::size_t buffer_offset = 0U;
  std::size_t size_bytes = 0U;

  [[nodiscard]] bool valid() const noexcept { return cpu_ptr != nullptr && gpu_address != 0U; }
};

struct Metal4ContextStats {
  std::uint64_t frames_begun = 0U;
  std::uint64_t command_buffers_committed = 0U;
  std::uint64_t allocator_resets = 0U;
  std::uint64_t fence_signals = 0U;
  std::uint64_t fence_waits = 0U;
  std::uint64_t constant_ring_allocations = 0U;
  std::uint64_t constant_ring_bytes_written = 0U;
  std::uint64_t resident_allocations = 0U;
  std::uint64_t gputrace_captures_completed = 0U;
  std::uint64_t deferred_retirements_queued = 0U;
  std::uint64_t deferred_retirements_completed = 0U;
  std::uint64_t active_persistent_view_slots = 0U;
  std::uint64_t free_persistent_view_slots = 0U;
  std::uint64_t pending_deferred_retirements = 0U;
};

// Core Metal 4.1 device, zero-copy UMA 512 MiB guest RAM buffer, triple-buffered
// MTL4CommandAllocator ring, MTL4CommandQueue, MTLResidencySet, MTL4ArgumentTable,
// MTLTextureViewPool, MTLSharedEvent fence synchronization, and MTLCaptureManager integration.
// Pure C++23 PIMPL header: zero Metal/Obj-C types leak to C++ callers.
class Metal4Context {
 public:
  static constexpr std::uint32_t max_frames_in_flight = 3U;

  struct Impl;

  Metal4Context();
  ~Metal4Context();

  Metal4Context(const Metal4Context&) = delete;
  Metal4Context& operator=(const Metal4Context&) = delete;
  Metal4Context(Metal4Context&&) = delete;
  Metal4Context& operator=(Metal4Context&&) = delete;

  // Initializes the Metal 4.1 context. Hard-asserts MTLGPUFamilyApple9 + MTLGPUFamilyMetal4.
  // When memory is non-null and initialized, wraps memory->physical_ram_backing_rw() (512 MiB)
  // in ONE zero-copy shared untracked MTLBuffer (newBufferWithBytesNoCopy:).
  [[nodiscard]] bool Initialize(xello::memory::Memory* memory,
                                const Metal4ContextConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;
  [[nodiscard]] const Metal4HardwareCapabilities& Capabilities() const noexcept;
  [[nodiscard]] const Metal4ContextConfig& Config() const noexcept;

  // Zero-copy 512 MiB guest physical RAM buffer accessors.
  [[nodiscard]] bool HasGuestRamBuffer() const noexcept;
  [[nodiscard]] std::uint64_t GuestRamGpuAddress() const noexcept;
  [[nodiscard]] std::size_t GuestRamSizeBytes() const noexcept;
  [[nodiscard]] const void* GuestRamCpuPointer() const noexcept;

  // Triple-buffered frame/command-buffer lifecycle (waits on MTLSharedEvent before allocator
  // reset).
  [[nodiscard]] bool BeginFrame(std::uint64_t wait_timeout_ms = 5000U);
  [[nodiscard]] std::uint64_t EndAndCommitFrame();
  [[nodiscard]] bool IsFrameActive() const noexcept;
  [[nodiscard]] std::uint32_t CurrentFrameSlot() const noexcept;

  // Zero-ObjC-allocation bump allocator inside the active frame's slice of the 16 MiB ring buffer.
  [[nodiscard]] ConstantRingSlice AllocateConstants(std::size_t size_bytes,
                                                    std::size_t alignment = 256U) noexcept;
  [[nodiscard]] std::size_t ConstantRingSlotCapacityBytes() const noexcept;
  [[nodiscard]] std::size_t ConstantRingSlotUsedBytes() const noexcept;

  // Explicit GPU <-> CPU synchronization via MTLSharedEvent.
  [[nodiscard]] std::uint64_t SignalFence();
  [[nodiscard]] bool WaitForFence(std::uint64_t fence_value,
                                  std::uint64_t timeout_ms = 5000U) const;
  [[nodiscard]] std::uint64_t CompletedFenceValue() const noexcept;
  [[nodiscard]] std::uint64_t LastSubmittedFenceValue() const noexcept;
  [[nodiscard]] std::uint64_t NextCommitFenceValue() const noexcept;
  void WaitForIdle(std::uint64_t timeout_ms = 5000U) const;

  // Programmatic MTLCaptureManager GPU trace support (--capture-frame=<N>).
  void ConfigureFrameCapture(std::optional<std::uint64_t> frame_index,
                             const std::filesystem::path& output_path);
  [[nodiscard]] bool SupportsGpuTraceCapture() const noexcept;
  [[nodiscard]] bool IsCaptureActive() const noexcept;
  [[nodiscard]] bool BeginGpuTraceCapture(const std::filesystem::path& output_path);
  void EndGpuTraceCapture();

  // Resource metadata & telemetry.
  [[nodiscard]] std::uint32_t TextureViewPoolCapacity() const noexcept;
  [[nodiscard]] std::uint32_t PersistentViewSlotCapacity() const noexcept;
  [[nodiscard]] std::uint32_t ActivePersistentViewSlotCount() const noexcept;
  [[nodiscard]] std::uint32_t FreePersistentViewSlotCount() const noexcept;
  [[nodiscard]] std::uint64_t TextureViewPoolBaseResourceId() const noexcept;
  [[nodiscard]] std::uint64_t ResidencySetAllocationCount() const noexcept;
  [[nodiscard]] std::size_t PendingRetirementCount() const noexcept;
  std::size_t DrainCompletedRetirements();
  [[nodiscard]] Metal4ContextStats Stats() const noexcept;

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] Metal4HardwareCapabilities ProbeMetal4Capabilities() noexcept;

}  // namespace xello::gpu::metal4
