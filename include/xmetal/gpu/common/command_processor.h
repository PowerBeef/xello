// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/common/pm4.h"
#include "xmetal/gpu/common/registers.h"
#include "xmetal/gpu/common/xenos.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace xmetal::memory {
class Memory;
}  // namespace xmetal::memory

namespace xmetal::gpu {

// Draw call descriptor delivered by CommandProcessor to ICommandBackend::OnDraw.
struct DrawCallInfo {
  PrimitiveType primitive_type = PrimitiveType::kNone;
  MajorMode major_mode = MajorMode::kExplicit;
  IndexSource index_source = IndexSource::kAutoIndex;
  IndexFormat index_format = IndexFormat::kInt16;
  Endian index_endian = Endian::kNone;
  std::uint32_t index_count = 0U;
  std::uint32_t index_buffer_phys_addr = 0U;
  std::uint32_t index_buffer_size_words = 0U;
  std::span<const std::uint32_t> inline_indices{};
  std::int32_t base_vertex = 0;
  std::uint32_t min_vertex_index = 0U;
  std::uint32_t max_vertex_index = 0U;
  std::uint32_t viz_query_info = 0U;

  [[nodiscard]] constexpr bool is_indexed() const noexcept {
    return index_source != IndexSource::kAutoIndex;
  }
};

// eDRAM resolve/copy descriptor delivered to ICommandBackend::OnResolve when a draw executes
// with RB_MODECONTROL::edram_mode == EdramMode::kCopy.
struct ResolveInfo {
  RbCopyControl copy_control{};
  std::uint32_t copy_dest_base_phys = 0U;
  RbCopyDestPitch copy_dest_pitch{};
  RbCopyDestInfo copy_dest_info{};
  std::uint32_t copy_dest_pixel_offset = 0U;
  RbSurfaceInfo surface_info{};
  RbColorInfo source_color_info{};
  RbDepthInfo source_depth_info{};
  std::uint32_t clear_color = 0U;
  std::uint32_t clear_color_hi = 0U;
  RbDepthClearValue depth_clear_value{};
  ScissorRect window_scissor{};
  PaScWindowOffset window_offset{};

  [[nodiscard]] constexpr bool is_depth_source() const noexcept {
    return copy_control.copy_src_select() >= 4U;
  }
};

// Pure C++23 graphics command execution backend implemented by Metal4GraphicsSystem (and mocks).
// Zero Metal or Objective-C headers are exposed across this boundary.
class ICommandBackend {
 public:
  ICommandBackend() = default;
  virtual ~ICommandBackend() = default;
  ICommandBackend(const ICommandBackend&) = delete;
  ICommandBackend& operator=(const ICommandBackend&) = delete;
  ICommandBackend(ICommandBackend&&) = delete;
  ICommandBackend& operator=(ICommandBackend&&) = delete;

  virtual void OnShaderLoad(ShaderType type, std::uint32_t guest_addr,
                            std::span<const std::uint32_t> ucode_words) = 0;
  virtual void OnDraw(const DrawCallInfo& info) = 0;
  virtual void OnResolve(const ResolveInfo& info) = 0;
  virtual void OnMemoryWrite(std::uint32_t physical_addr, std::uint64_t value, bool is_64bit,
                             Endian endian) = 0;
  virtual void OnEventWrite(std::uint32_t event_type) = 0;
  virtual void OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width, std::uint32_t height) = 0;

  virtual void OnFlushPendingWork() {}
  virtual bool WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns = 0U) {
    (void)fence_value;
    (void)timeout_ns;
    return true;
  }
  virtual void OnInterrupt(std::uint32_t cpu_mask) { (void)cpu_mask; }
  virtual void OnInvalidateState(std::uint32_t state_mask) { (void)state_mask; }
};

// Counters exposed by CommandProcessor for diagnostics, profiling, and unit verification.
struct CommandProcessorStats {
  std::uint64_t packets_processed = 0U;
  std::uint64_t indirect_buffers_executed = 0U;
  std::uint64_t draws_dispatched = 0U;
  std::uint64_t resolves_dispatched = 0U;
  std::uint64_t shaders_loaded = 0U;
  std::uint64_t swaps_executed = 0U;
  std::uint64_t unknown_packets = 0U;
  std::uint64_t predicated_packets_skipped = 0U;

  [[nodiscard]] constexpr bool operator==(const CommandProcessorStats&) const noexcept = default;
};

// Xenos R500 PM4 ring-buffer and indirect-buffer command processor.
// Supports both an asynchronous QOS_CLASS_USER_INTERACTIVE worker thread and deterministic
// synchronous execution (ProcessRingBufferOnce / ExecuteIndirectBuffer) for tests.
class CommandProcessor {
 public:
  // Ring buffer size is 2^(rb_log2_size + 3) bytes = 2^(rb_log2_size + 1) dwords.
  // Capped at 26 (512 MiB == physical RAM size) to avoid uint32_t overflow.
  static constexpr std::uint32_t max_ring_buffer_log2_size = 26U;
  static constexpr std::uint32_t max_indirect_buffer_depth = 16U;

  explicit CommandProcessor(xmetal::memory::Memory* memory, ICommandBackend* backend = nullptr);
  ~CommandProcessor();

  CommandProcessor(const CommandProcessor&) = delete;
  CommandProcessor& operator=(const CommandProcessor&) = delete;
  CommandProcessor(CommandProcessor&&) = delete;
  CommandProcessor& operator=(CommandProcessor&&) = delete;

  void SetBackend(ICommandBackend* backend) noexcept;

  bool InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size);
  void EnableReadPointerWriteBack(std::uint32_t ptr, std::uint32_t block_size_log2);
  void UpdateWritePointer(std::uint32_t wptr);

  void StartWorkerThread();
  void StopWorkerThread() noexcept;
  void RequestStop() noexcept;
  void ClearStopRequest() noexcept;

  // Deterministic synchronous execution helpers (safe when worker thread is stopped).
  std::size_t ProcessRingBufferOnce();
  bool ExecuteIndirectBuffer(std::uint32_t ib_addr, std::uint32_t ib_size_words);

  // Blocks until the worker catches read_pointer() == write_pointer() or timeout expires.
  bool WaitUntilIdle(std::uint64_t timeout_ms = 5000U);

  [[nodiscard]] bool IsWorkerRunning() const noexcept;
  [[nodiscard]] std::uint32_t read_pointer() const noexcept {
    return read_pointer_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t write_pointer() const noexcept {
    return write_pointer_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t ring_buffer_base() const noexcept;
  [[nodiscard]] std::uint32_t ring_buffer_log2_size() const noexcept;
  [[nodiscard]] std::uint32_t ring_buffer_size_dwords() const noexcept;
  [[nodiscard]] std::uint32_t read_pointer_writeback_ptr() const noexcept;

  [[nodiscard]] RegisterFile& register_file() noexcept { return register_file_; }
  [[nodiscard]] const RegisterFile& register_file() const noexcept { return register_file_; }

  [[nodiscard]] CommandProcessorStats Stats() const noexcept;
  void ResetStats() noexcept;

  // Normalizes a guest physical mirror address (0xA/0xC/0xE) or raw 29-bit physical address
  // into a 0..512 MiB physical byte offset. Returns false for non-physical/out-of-range inputs.
  [[nodiscard]] static bool NormalizePhysicalAddress(std::uint32_t guest_or_phys_addr,
                                                     std::uint32_t* out_phys_addr) noexcept;

 private:
  void WorkerThreadMain();

  bool ReadPhysicalWord(std::uint32_t phys_addr, Endian endian,
                        std::uint32_t* out_value) const noexcept;
  bool WritePhysicalWord(std::uint32_t phys_addr, std::uint32_t value, Endian endian) noexcept;
  void WriteBackReadPointer(std::uint32_t rptr) noexcept;

  bool ExecuteIndirectBufferInternal(std::uint32_t ib_addr, std::uint32_t ib_size_words,
                                     std::uint32_t depth);
  void ExecutePacket(std::uint32_t header, std::span<const std::uint32_t> payload,
                     std::uint32_t depth);
  void ExecutePacketType0(std::uint32_t header, std::span<const std::uint32_t> payload);
  void ExecutePacketType3(std::uint32_t header, std::span<const std::uint32_t> payload,
                          std::uint32_t depth);

  void ExecuteSetConstant(std::span<const std::uint32_t> payload);
  void ExecuteSetConstant2(std::span<const std::uint32_t> payload);
  void ExecuteLoadAluConstant(std::span<const std::uint32_t> payload);
  void ExecuteRegRmw(std::span<const std::uint32_t> payload);
  void ExecuteCondWrite(std::span<const std::uint32_t> payload);
  void ExecuteWaitRegMem(std::span<const std::uint32_t> payload);
  void ExecuteMemWrite(std::span<const std::uint32_t> payload);
  void ExecuteEventWrite(std::span<const std::uint32_t> payload);
  void ExecuteEventWriteShd(std::span<const std::uint32_t> payload);
  void ExecuteEventWriteExt(std::span<const std::uint32_t> payload);
  void ExecuteImLoad(std::span<const std::uint32_t> payload);
  void ExecuteImLoadImmediate(std::span<const std::uint32_t> payload);
  void ExecuteDrawIndx(std::span<const std::uint32_t> payload);
  void ExecuteDrawIndx2(std::span<const std::uint32_t> payload);
  void ExecuteXeSwap(std::span<const std::uint32_t> payload);

  void DispatchDrawOrResolve(const DrawCallInfo& draw_info);
  [[nodiscard]] ResolveInfo BuildResolveInfo() const noexcept;
  [[nodiscard]] bool IsPredicatePassing() const noexcept { return (bin_mask_ & bin_select_) != 0U; }

  xmetal::memory::Memory* memory_ = nullptr;
  std::atomic<ICommandBackend*> backend_{nullptr};
  RegisterFile register_file_;

  mutable std::mutex ring_mutex_;
  std::condition_variable ring_cv_;
  std::condition_variable idle_cv_;
  std::uint32_t rb_base_raw_ = 0U;
  std::uint32_t rb_base_phys_ = 0U;
  std::uint32_t rb_log2_size_ = 0U;
  std::uint32_t rb_size_dwords_ = 0U;
  bool rb_initialized_ = false;
  std::uint32_t rptr_writeback_ptr_ = 0U;
  std::uint32_t rptr_writeback_block_log2_ = 0U;

  std::atomic<std::uint32_t> read_pointer_{0U};
  std::atomic<std::uint32_t> write_pointer_{0U};

  std::atomic<bool> stop_requested_{false};
  mutable std::mutex worker_mutex_;
  bool worker_running_ = false;
  std::thread worker_thread_;

  // Predicated tiling masks (default all-ones so predicated packets execute unless masked).
  std::uint64_t bin_mask_ = 0xFFFFFFFFFFFFFFFFULL;
  std::uint64_t bin_select_ = 0xFFFFFFFFFFFFFFFFULL;

  // Reusable scratch buffers (zero per-packet heap churn in steady state).
  std::vector<std::uint32_t> packet_scratch_;
  std::vector<std::uint32_t> shader_scratch_;

  mutable std::mutex stats_mutex_;
  CommandProcessorStats stats_{};
};

}  // namespace xmetal::gpu
