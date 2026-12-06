// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/apu/xma_context.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::apu {

// Xbox 360 Southbridge Hardware XMA MMIO Register Map (base = 0x7FEA0000, size = 0x10000).
// Retail Xbox 360 software accesses these southbridge registers little-endian via `lwbrx`/`stwbrx`.
inline constexpr std::uint32_t xma_mmio_base_addr = 0x7FEA0000U;
inline constexpr std::uint32_t xma_mmio_region_size = 0x00010000U;

inline constexpr std::uint32_t xma_mmio_reg_window_base = 0x1800U;  // 0x1800..0x1FFC (512 dwords)
inline constexpr std::uint32_t xma_mmio_reg_window_words = 512U;
inline constexpr std::uint32_t xma_mmio_mask_word_count = max_xma_contexts / 32U;  // 10 words

// Authentic retail Xbox 360 XMA control & status registers (word index = offset / 4):
inline constexpr std::uint32_t xma_mmio_context_array_ptr = 0x1800U;  // 0x0600 ContextArrayAddress
inline constexpr std::uint32_t xma_mmio_hardware_control = 0x1804U;   // 0x0601 HardwareReset/Enable
inline constexpr std::uint32_t xma_mmio_current_context = 0x1818U;    // 0x0606 CurrentContextIndex
inline constexpr std::uint32_t xma_mmio_next_context = 0x181CU;       // 0x0607 NextContextIndex

// Authentic 320-context bitmask register banks (10 x uint32_t LE words each, 32 contexts/word):
inline constexpr std::uint32_t xma_mmio_status_mask_base = 0x1900U;  // 0x1900..0x1924 (read-only)
inline constexpr std::uint32_t xma_mmio_kick_mask_base = 0x1940U;    // 0x0650..0x0659 ContextKick
inline constexpr std::uint32_t xma_mmio_lock_mask_base = 0x1A40U;    // 0x0690..0x0699 ContextLock
inline constexpr std::uint32_t xma_mmio_clear_mask_base = 0x1A80U;   // 0x06A0..0x06A9 ContextClear

// Semantic aliases mapping enable/disable masks directly to authentic Kick/Lock register banks:
inline constexpr std::uint32_t xma_mmio_enable_mask_base = xma_mmio_kick_mask_base;
inline constexpr std::uint32_t xma_mmio_disable_mask_base = xma_mmio_lock_mask_base;

struct XmaDecoderConfig {
  bool enable_worker_thread = true;
  std::uint32_t worker_cadence_us = 2667U;  // 2.67 ms (2x XAudio2 frame rate for low XMA latency)
};

struct XmaDecoderStats {
  std::uint32_t contexts_active = 0U;
  std::uint32_t contexts_allocated = 0U;
  std::uint32_t muted_contexts = 0U;
  std::uint64_t packets_decoded = 0U;
  std::uint64_t frames_decoded = 0U;
  std::uint64_t subframes_written = 0U;
  std::uint64_t mmio_kicks = 0U;
  std::uint64_t worker_cycles = 0U;
  std::uint64_t worker_lock_contention_skips = 0U;
  std::uint64_t notify_fast_paths = 0U;
  std::uint64_t last_cycle_duration_us = 0U;
  std::uint64_t max_cycle_duration_us = 0U;
  bool work_interval_active = false;
};

// Manages all 320 Xbox 360 hardware XMA/XMA2 decoding contexts, hooks MMIO 0x7FEA0000,
// and drives decoding on a dedicated QOS_CLASS_USER_INTERACTIVE worker thread outside CoreAudio's
// hardware RT os_workgroup_t (never holding mutexes or running libavcodec inside an RT workgroup).
class XmaDecoder {
 public:
  XmaDecoder() = default;
  ~XmaDecoder();

  XmaDecoder(const XmaDecoder&) = delete;
  XmaDecoder& operator=(const XmaDecoder&) = delete;
  XmaDecoder(XmaDecoder&&) = delete;
  XmaDecoder& operator=(XmaDecoder&&) = delete;

  bool Initialize(xello::memory::Memory* memory, const XmaDecoderConfig& config = {});
  void Shutdown() noexcept;

  // Hooks/unhooks XMA MMIO register space at 0x7FEA0000 inside Memory::mmio_registry().
  bool RegisterMmioHandlers(xello::memory::Memory& memory);
  void UnregisterMmioHandlers(xello::memory::Memory& memory) noexcept;

  // Sets the contiguous 320 x 64-byte guest RAM context table base pointer (also settable via
  // MMIO 0x7FEA1800) or binds an individual context's guest RAM address.
  void SetContextArrayPtr(std::uint32_t guest_base_ptr) noexcept;
  [[nodiscard]] std::uint32_t context_array_ptr() const noexcept {
    return context_array_ptr_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t context_array_phys_ptr() const noexcept {
    return context_array_phys_.load(std::memory_order_acquire);
  }
  bool BindContextGuestPtr(std::uint32_t context_id, std::uint32_t guest_ptr) noexcept;

  // Direct hardware control operations (also dispatched by MMIO writes at 0x7FEA0000).
  bool EnableContext(std::uint32_t context_id) noexcept;
  bool DisableContext(std::uint32_t context_id) noexcept;
  bool ClearContext(std::uint32_t context_id) noexcept;
  bool ResetContext(std::uint32_t context_id) noexcept;
  bool KickContext(std::uint32_t context_id) noexcept;
  bool LockContext(std::uint32_t context_id) noexcept;
  bool TryLockContext(std::uint32_t context_id) noexcept;
  bool UnlockContext(std::uint32_t context_id) noexcept;

  // Deterministic synchronous processing helpers (for tests and single-step debugging).
  std::uint32_t TickOnce();
  XmaWorkResult ProcessContext(std::uint32_t context_id);

  // Direct MMIO handlers (host-endian 32-bit register values).
  [[nodiscard]] std::uint32_t HandleMmioRead32(std::uint32_t guest_address) const noexcept;
  void HandleMmioWrite32(std::uint32_t guest_address, std::uint32_t value) noexcept;

  [[nodiscard]] XmaContext* context(std::uint32_t context_id) noexcept;
  [[nodiscard]] const XmaContext* context(std::uint32_t context_id) const noexcept;

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsWorkerRunning() const noexcept {
    return worker_running_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsWorkIntervalActive() const noexcept {
    return work_interval_active_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsMmioRegistered() const noexcept {
    return mmio_registered_.load(std::memory_order_acquire);
  }

  [[nodiscard]] XmaDecoderStats CaptureStats() const noexcept;

 private:
  void WorkerThreadMain();
  void NotifyWorker() noexcept;
  void EnableContextNoNotify(std::uint32_t context_id) noexcept;
  void KickContextNoNotify(std::uint32_t context_id) noexcept;
  std::uint32_t TickOnceInternal(bool non_blocking);
  XmaWorkResult ProcessContextInternal(std::uint32_t context_id, bool non_blocking,
                                       std::uint32_t max_frames_override = 0U);

  XmaDecoderConfig config_{};
  xello::memory::Memory* memory_ = nullptr;
  std::array<XmaContext, max_xma_contexts> contexts_{};

  std::atomic<bool> initialized_{false};
  std::atomic<bool> mmio_registered_{false};
  std::atomic<bool> worker_running_{false};
  std::atomic<bool> work_interval_active_{false};

  // Guest/control-written atomics isolated on their own 128-byte Apple Silicon cache line.
  alignas(128) std::atomic<std::uint32_t> context_array_ptr_{0U};
  std::atomic<std::uint32_t> context_array_phys_{0U};
  std::atomic<std::uint32_t> hardware_control_reg_{0U};
  mutable std::atomic<std::uint32_t> current_context_index_{0U};
  mutable std::atomic<std::uint32_t> next_context_index_{0U};
  std::atomic<std::uint32_t> last_locked_context_{max_xma_contexts};
  std::atomic<std::uint64_t> mmio_kicks_{0U};
  std::atomic<std::uint64_t> notify_fast_paths_{0U};

  // Backing register file for remaining hardware config/status registers in 0x1800..0x1FFC.
  std::array<std::atomic<std::uint32_t>, xma_mmio_reg_window_words> mmio_regs_{};

  // Atomic bitmasks tracking enabled & kicked contexts (10 x 32 bits = 320 contexts) for O(active)
  // scan via std::countr_zero without touching inactive context cache lines. Isolated on separate
  // 128-byte cache lines to prevent cross-core false sharing under 128-320 voice saturation.
  alignas(128) std::array<std::atomic<std::uint32_t>, xma_mmio_mask_word_count> enabled_mask_{};
  alignas(128) std::array<std::atomic<std::uint32_t>, xma_mmio_mask_word_count> kicked_mask_{};

  // Worker-written telemetry & fair round-robin scheduling cursors on their own 128-byte line.
  alignas(128) std::atomic<std::uint64_t> total_packets_decoded_{0U};
  std::atomic<std::uint64_t> total_frames_decoded_{0U};
  std::atomic<std::uint64_t> total_subframes_written_{0U};
  std::atomic<std::uint64_t> worker_cycles_{0U};
  std::atomic<std::uint64_t> worker_lock_contention_skips_{0U};
  std::atomic<std::uint64_t> last_cycle_duration_ns_{0U};
  std::atomic<std::uint64_t> max_cycle_duration_ns_{0U};
  std::atomic<std::uint32_t> rr_word_cursor_{0U};
  std::atomic<std::uint32_t> rr_bit_cursor_{0U};

  // Dekker seq_cst fast-path wakeup flags (zero mutex/condvar syscalls when worker is awake).
  alignas(128) std::atomic<bool> kick_pending_atomic_{false};
  std::atomic<bool> worker_waiting_{false};
  std::atomic<bool> stop_requested_atomic_{false};

  mutable std::mutex worker_mutex_;
  std::condition_variable worker_cv_;
  bool stop_requested_ = false;
  bool kick_pending_ = false;
  std::thread worker_thread_;
};

}  // namespace xello::apu
