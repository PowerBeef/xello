// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::gpu {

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
  ScissorRect screen_scissor{};
  PaScWindowOffset window_offset{};

  [[nodiscard]] constexpr bool is_depth_source() const noexcept {
    return copy_control.copy_src_select() >= 4U;
  }
};

// Visibility/occlusion query descriptor delivered to ICommandBackend::OnVizQuery.
struct VizQueryInfo {
  std::uint32_t query_id = 0U;
  bool is_end = false;
  std::uint32_t raw_word0 = 0U;
  std::uint32_t guest_addr = 0U;
  Endian endian = Endian::k8in32;
  std::uint32_t default_sample_count = 1U;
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
  // Optional async GPU-timeline memory write (e.g., PM4_MEM_WRITE / PM4_EVENT_WRITE_{SHD,EXT}).
  // Returning true transfers ownership of endian-swapping and writing raw_words to guest physical
  // RAM on the GPU timeline in strict command order, skipping the blocking CPU fallback.
  virtual bool OnDeferredMemoryWrite(std::uint32_t physical_addr,
                                     std::span<const std::uint32_t> raw_words, Endian endian) {
    (void)physical_addr;
    (void)raw_words;
    (void)endian;
    return false;
  }
  virtual void OnRingIdle() {}
  virtual void OnEventWrite(std::uint32_t event_type) = 0;
  virtual void OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width, std::uint32_t height) = 0;
  // Full-fidelity PM4_XE_SWAP delivery (frontbuffer + optional SQ_TEX fetch constant). Defaults to
  // the legacy OnSwap(ptr, w, h) so existing backends/mocks stay source-compatible.
  virtual void OnSwapSurface(const SwapSurfaceInfo& info) {
    OnSwap(info.frontbuffer_ptr, info.width, info.height);
  }

  virtual void OnFlushPendingWork() {}
  virtual bool WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns = 0U) {
    (void)fence_value;
    (void)timeout_ns;
    return true;
  }
  virtual void OnInterrupt(std::uint32_t cpu_mask) { (void)cpu_mask; }
  virtual void OnInvalidateState(std::uint32_t state_mask) { (void)state_mask; }
  virtual void OnVizQuery(const VizQueryInfo& info) { (void)info; }
  virtual void OnEventWriteZpd(std::uint32_t event_type, std::uint32_t guest_addr) {
    (void)event_type;
    (void)guest_addr;
  }
  [[nodiscard]] virtual bool HandlesEventWriteZpd() const noexcept { return false; }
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
  std::uint64_t cond_exec_skipped = 0U;
  std::uint64_t bin_predicated_draws_skipped = 0U;
  std::uint64_t viz_queries_executed = 0U;
  std::uint64_t zpd_events_written = 0U;
  std::uint64_t indirect_buffer_scratch_reallocs = 0U;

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
  static constexpr std::size_t default_ib_depth0_reserve_words = 16384U;
  static constexpr std::size_t default_ib_nested_reserve_words = 2048U;
  static constexpr std::size_t max_instruction_memory_dwords = 3072U;

  explicit CommandProcessor(xello::memory::Memory* memory, ICommandBackend* backend = nullptr);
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

  // Configures the bounded watchdog timeout (ms) for PM4_WAIT_REG_MEM (default 5000 ms).
  void SetWaitRegMemTimeoutMs(std::uint64_t timeout_ms) noexcept {
    wait_reg_mem_timeout_ms_.store(timeout_ms, std::memory_order_release);
  }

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

  // Writes a GPU register (e.g., from guest Xenos MMIO) with full side effects including
  // SCRATCH_REG0..7 memory writeback and WAIT_REG_MEM wakeup.
  void WriteRegister(std::uint32_t reg_index, std::uint32_t value);

  [[nodiscard]] CommandProcessorStats Stats() const noexcept;
  void ResetStats() noexcept;
  void Reset() noexcept;

  // Diagnostic accessors for D3D9-GAP-13 pre-reserved per-depth IB scratch pool verification.
  [[nodiscard]] std::size_t IndirectBufferScratchCapacity(std::uint32_t depth) const noexcept;
  [[nodiscard]] const std::uint32_t* IndirectBufferScratchData(std::uint32_t depth) const noexcept;

  [[nodiscard]] std::uint64_t bin_mask() const noexcept;
  [[nodiscard]] std::uint64_t bin_select() const noexcept;
  [[nodiscard]] bool predication_active() const noexcept;
  [[nodiscard]] bool predication_skip() const noexcept;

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
  void WriteBackReadPointerLocked(std::uint32_t rptr) noexcept;
  void MaybeWriteBackScratchRegister(std::uint32_t reg_index, std::uint32_t value,
                                     bool notify_backend) noexcept;

  bool ExecuteIndirectBufferInternal(std::uint32_t ib_addr, std::uint32_t ib_size_words,
                                     std::uint32_t depth);
  std::uint32_t ExecutePacket(std::uint32_t header, std::span<const std::uint32_t> payload,
                              std::uint32_t depth);
  void ExecutePacketType0(std::uint32_t header, std::span<const std::uint32_t> payload);
  std::uint32_t ExecutePacketType3(std::uint32_t header, std::span<const std::uint32_t> payload,
                                   std::uint32_t depth);

  void ExecuteSetPredication(std::span<const std::uint32_t> payload);
  void ExecuteVizQuery(std::span<const std::uint32_t> payload);
  std::uint32_t ExecuteCondExec(std::span<const std::uint32_t> payload);
  void ExecuteSetConstant(std::span<const std::uint32_t> payload);
  void ExecuteSetConstant2(std::span<const std::uint32_t> payload);
  void ExecuteLoadAluConstant(std::span<const std::uint32_t> payload);
  void ExecuteRegRmw(std::span<const std::uint32_t> payload);
  void ExecuteCondWrite(std::span<const std::uint32_t> payload);
  void ExecuteWaitRegMem(std::span<const std::uint32_t> payload);
  void ExecuteMemWrite(std::span<const std::uint32_t> payload);
  void ExecuteRegToMem(std::span<const std::uint32_t> payload);
  void ExecuteEventWrite(std::span<const std::uint32_t> payload);
  void ExecuteEventWriteShd(std::span<const std::uint32_t> payload);
  void ExecuteEventWriteExt(std::span<const std::uint32_t> payload);
  void ExecuteEventWriteZpd(std::span<const std::uint32_t> payload);
  void ExecuteImLoad(std::span<const std::uint32_t> payload);
  void ExecuteImLoadImmediate(std::span<const std::uint32_t> payload);
  void CommitInstructionMemoryLoad(ShaderType shader_type, std::uint32_t guest_addr,
                                   std::uint32_t start_dwords,
                                   std::span<const std::uint32_t> loaded_words);
  void ExecuteDrawIndx(std::span<const std::uint32_t> payload, bool predicated = false);
  void ExecuteDrawIndx2(std::span<const std::uint32_t> payload, bool predicated = false);
  void ExecuteDrawIndxBin(std::span<const std::uint32_t> payload, bool predicated = false);
  void ExecuteDrawIndx2Bin(std::span<const std::uint32_t> payload, bool predicated = false);
  void ExecuteXeSwap(std::span<const std::uint32_t> payload);

  void DispatchDrawOrResolve(const DrawCallInfo& draw_info, bool predicated = false);
  [[nodiscard]] ResolveInfo BuildResolveInfo() const noexcept;
  [[nodiscard]] bool ClipResolveToDrawRect(const DrawCallInfo& draw_info,
                                           ResolveInfo* resolve) const noexcept;
  [[nodiscard]] bool IsPredicatePassing() const noexcept;

  xello::memory::Memory* memory_ = nullptr;
  std::atomic<ICommandBackend*> backend_{nullptr};
  RegisterFile register_file_;

  mutable std::mutex ring_mutex_;
  std::condition_variable ring_cv_;
  std::condition_variable idle_cv_;
  std::uint32_t rb_base_raw_ = 0U;
  std::uint32_t rb_base_phys_ = 0U;
  std::uint32_t rb_log2_size_ = 0U;
  std::uint32_t rb_size_dwords_ = 0U;
  std::atomic<bool> rb_initialized_{false};
  std::atomic<std::uint64_t> rb_generation_{0U};
  std::uint32_t rptr_writeback_ptr_ = 0U;
  std::uint32_t rptr_writeback_block_log2_ = 0U;

  std::atomic<std::uint32_t> read_pointer_{0U};
  std::atomic<std::uint32_t> write_pointer_{0U};
  std::atomic<std::uint64_t> wait_reg_mem_timeout_ms_{5000U};

  std::atomic<bool> stop_requested_{false};
  bool worker_busy_ = false;
  std::atomic<std::thread::id> worker_tid_{};
  mutable std::mutex worker_mutex_;
  bool worker_running_ = false;
  std::thread worker_thread_;

  // Predicated tiling masks (default all-ones so predicated packets execute unless masked) and
  // conditional rendering / visibility query tracking state. Stored atomically so hot per-packet
  // and per-draw checks avoid mutex contention.
  static constexpr std::uint8_t k_predication_active_bit = 1U << 0U;
  static constexpr std::uint8_t k_predication_skip_bit = 1U << 1U;
  std::atomic<std::uint64_t> bin_mask_{0xFFFFFFFFFFFFFFFFULL};
  std::atomic<std::uint64_t> bin_select_{0xFFFFFFFFFFFFFFFFULL};
  std::atomic<std::uint8_t> predication_state_{0U};
  std::uint32_t active_viz_query_id_ = 0U;
  bool viz_query_active_ = false;
  std::uint32_t event_write_shd_counter_ = 0U;
  std::uint32_t zpd_fallback_sample_count_ = 0U;

  // Reusable scratch buffers (zero per-packet / per-IB heap churn in steady state).
  std::vector<std::uint32_t> packet_scratch_;
  std::vector<std::uint32_t> shader_scratch_;
  std::vector<std::uint32_t> bin_draw_scratch_;
  std::array<std::vector<std::uint32_t>, max_indirect_buffer_depth> ib_scratch_{};

  // Per-stage Sequencer Instruction Memory mirror (supports split & non-zero start_dwords IM loads
  // with zero steady-state heap allocations).
  std::array<std::array<std::uint32_t, max_instruction_memory_dwords>, 2U> im_store_{};
  std::array<std::uint32_t, 2U> im_loaded_end_{};
  std::array<bool, 2U> im_has_base_chunk_{};

  // Parsed pass-through vertex fetch metadata for the currently loaded vertex shader so
  // screen-space `EdramMode::kCopy` `kRectangleList` resolves clip accurately to their rasterized
  // vertices (eliminating out-of-tile predicated resolve overwrites & premature clears).
  struct ResolveVsFetchDesc {
    bool valid = false;
    std::uint8_t vf_slot = 0U;
    std::uint8_t stride_dwords = 2U;
    std::int32_t offset_dwords = 0;
  };
  ResolveVsFetchDesc vs_resolve_vfetch_{};

  // Lock-free relaxed counters for hot per-packet / per-draw stats (eliminates 20,000+ mutex
  // lock/unlock pairs per frame while keeping CommandProcessorStats snapshot reads TSan-clean).
  struct AtomicStats {
    std::atomic<std::uint64_t> packets_processed{0U};
    std::atomic<std::uint64_t> indirect_buffers_executed{0U};
    std::atomic<std::uint64_t> draws_dispatched{0U};
    std::atomic<std::uint64_t> resolves_dispatched{0U};
    std::atomic<std::uint64_t> shaders_loaded{0U};
    std::atomic<std::uint64_t> swaps_executed{0U};
    std::atomic<std::uint64_t> unknown_packets{0U};
    std::atomic<std::uint64_t> predicated_packets_skipped{0U};
    std::atomic<std::uint64_t> cond_exec_skipped{0U};
    std::atomic<std::uint64_t> bin_predicated_draws_skipped{0U};
    std::atomic<std::uint64_t> viz_queries_executed{0U};
    std::atomic<std::uint64_t> zpd_events_written{0U};
    std::atomic<std::uint64_t> indirect_buffer_scratch_reallocs{0U};
  };
  AtomicStats stats_{};
};

}  // namespace xello::gpu
