// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/xma_decoder.h"

#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"

#include <bit>
#include <chrono>
#include <system_error>

namespace xello::apu {

namespace {

void UpdateAtomicMax(std::atomic<std::uint64_t>& target, std::uint64_t candidate) noexcept {
  std::uint64_t current = target.load(std::memory_order_relaxed);
  while (candidate > current &&
         !target.compare_exchange_weak(current, candidate, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
  }
}

}  // namespace

XmaDecoder::~XmaDecoder() {
  Shutdown();
}

bool XmaDecoder::Initialize(xello::memory::Memory* memory, const XmaDecoderConfig& config) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  config_ = config;
  if (config_.worker_cadence_us < 250U) {
    config_.worker_cadence_us = 250U;
  }
  memory_ = memory;
  context_array_ptr_.store(0U, std::memory_order_release);
  context_array_phys_.store(0U, std::memory_order_release);
  hardware_control_reg_.store(0U, std::memory_order_release);
  current_context_index_.store(0U, std::memory_order_release);
  next_context_index_.store(0U, std::memory_order_release);
  last_locked_context_.store(max_xma_contexts, std::memory_order_release);
  for (auto& reg : mmio_regs_) {
    reg.store(0U, std::memory_order_relaxed);
  }
  total_packets_decoded_.store(0U, std::memory_order_relaxed);
  total_frames_decoded_.store(0U, std::memory_order_relaxed);
  total_subframes_written_.store(0U, std::memory_order_relaxed);
  mmio_kicks_.store(0U, std::memory_order_relaxed);
  worker_cycles_.store(0U, std::memory_order_relaxed);
  worker_lock_contention_skips_.store(0U, std::memory_order_relaxed);
  notify_fast_paths_.store(0U, std::memory_order_relaxed);
  last_cycle_duration_ns_.store(0U, std::memory_order_relaxed);
  max_cycle_duration_ns_.store(0U, std::memory_order_relaxed);
  rr_word_cursor_.store(0U, std::memory_order_relaxed);
  rr_bit_cursor_.store(0U, std::memory_order_relaxed);
  work_interval_active_.store(false, std::memory_order_release);
  kick_pending_atomic_.store(false, std::memory_order_release);
  worker_waiting_.store(false, std::memory_order_release);
  stop_requested_atomic_.store(false, std::memory_order_release);

  for (auto& word : enabled_mask_) {
    word.store(0U, std::memory_order_relaxed);
  }
  for (auto& word : kicked_mask_) {
    word.store(0U, std::memory_order_relaxed);
  }
  for (std::uint32_t i = 0U; i < max_xma_contexts; ++i) {
    contexts_[i].Initialize(i, memory_, 0U);
  }

  if (memory_ != nullptr) {
    (void)RegisterMmioHandlers(*memory_);
  }

  initialized_.store(true, std::memory_order_release);

  if (config_.enable_worker_thread) {
    {
      std::scoped_lock lock(worker_mutex_);
      stop_requested_ = false;
      kick_pending_ = false;
    }
    worker_running_.store(true, std::memory_order_release);
    worker_thread_ = xello::base::SpawnThread(xello::base::ThreadRole::kAudioRealtime, "xello-xma",
                                              [this]() { WorkerThreadMain(); });
  }
  return true;
}

void XmaDecoder::Shutdown() noexcept {
  initialized_.store(false, std::memory_order_release);

  // 1. Unregister MMIO 0x7FEA0000 FIRST before draining/stopping the worker thread so no late
  //    guest MMIO writes can arrive during teardown (MED-05).
  if (memory_ != nullptr && mmio_registered_.load(std::memory_order_acquire)) {
    UnregisterMmioHandlers(*memory_);
  }

  // 2. Stop and join worker thread cleanly.
  stop_requested_atomic_.store(true, std::memory_order_seq_cst);
  std::thread thread_to_join;
  {
    std::scoped_lock lock(worker_mutex_);
    stop_requested_ = true;
    thread_to_join = std::move(worker_thread_);
  }
  worker_cv_.notify_all();

  if (thread_to_join.joinable()) {
    try {
      thread_to_join.join();
    } catch (const std::system_error& err) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kApu,
                      "XmaDecoder: failed to join worker thread: {}", err.what());
    }
  }
  worker_running_.store(false, std::memory_order_release);
  work_interval_active_.store(false, std::memory_order_release);
  worker_waiting_.store(false, std::memory_order_release);
  kick_pending_atomic_.store(false, std::memory_order_release);

  // 3. Clear all 320 contexts and release pre-allocated libavcodec/scratch resources.
  for (auto& word : enabled_mask_) {
    word.store(0U, std::memory_order_release);
  }
  for (auto& word : kicked_mask_) {
    word.store(0U, std::memory_order_release);
  }
  for (std::uint32_t i = 0U; i < max_xma_contexts; ++i) {
    contexts_[i].Initialize(i, nullptr, 0U);
  }

  last_locked_context_.store(max_xma_contexts, std::memory_order_release);
  memory_ = nullptr;
}

bool XmaDecoder::RegisterMmioHandlers(xello::memory::Memory& memory) {
  if (mmio_registered_.load(std::memory_order_acquire)) {
    return true;
  }
  const bool registered = memory.mmio_registry().RegisterRange(
      xma_mmio_base_addr, xma_mmio_region_size,
      [this](std::uint32_t addr) { return HandleMmioRead32(addr); },
      [this](std::uint32_t addr, std::uint32_t value) { HandleMmioWrite32(addr, value); },
      "xma_decoder");
  if (registered) {
    mmio_registered_.store(true, std::memory_order_release);
  }
  return registered;
}

void XmaDecoder::UnregisterMmioHandlers(xello::memory::Memory& memory) noexcept {
  if (!mmio_registered_.exchange(false, std::memory_order_acq_rel)) {
    return;
  }
  (void)memory.mmio_registry().UnregisterRange(xma_mmio_base_addr);
}

void XmaDecoder::SetContextArrayPtr(std::uint32_t guest_base_ptr) noexcept {
  context_array_ptr_.store(guest_base_ptr, std::memory_order_release);
  const std::uint32_t phys = xello::memory::Memory::IsPhysicalMirrorAddress(guest_base_ptr)
                                 ? xello::memory::Memory::PhysicalMirrorToPhysical(guest_base_ptr)
                                 : guest_base_ptr;
  context_array_phys_.store(phys, std::memory_order_release);
  for (std::uint32_t i = 0U; i < max_xma_contexts; ++i) {
    const std::uint32_t ptr =
        (guest_base_ptr != 0U) ? (guest_base_ptr + (i * xma_context_guest_bytes)) : 0U;
    contexts_[i].SetGuestPtr(ptr);
  }
}

bool XmaDecoder::BindContextGuestPtr(std::uint32_t context_id, std::uint32_t guest_ptr) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  contexts_[context_id].SetGuestPtr(guest_ptr);
  return true;
}

void XmaDecoder::EnableContextNoNotify(std::uint32_t context_id) noexcept {
  // Fused codec preparation + context enable under a single per-context mutex acquisition before
  // publishing bitmask visibility to the decode worker (HIGH-12).
  contexts_[context_id].PrepareAndEnable();
  const std::uint32_t word_idx = context_id >> 5U;
  const std::uint32_t bit_mask = 1U << (context_id & 31U);
  enabled_mask_[word_idx].fetch_or(bit_mask, std::memory_order_release);
  kicked_mask_[word_idx].fetch_or(bit_mask, std::memory_order_release);
  mmio_kicks_.fetch_add(1U, std::memory_order_relaxed);
}

void XmaDecoder::KickContextNoNotify(std::uint32_t context_id) noexcept {
  if (!contexts_[context_id].is_codec_ready_atomic()) {
    contexts_[context_id].PrepareCodec();
  }
  const std::uint32_t word_idx = context_id >> 5U;
  const std::uint32_t bit_mask = 1U << (context_id & 31U);
  kicked_mask_[word_idx].fetch_or(bit_mask, std::memory_order_release);
  mmio_kicks_.fetch_add(1U, std::memory_order_relaxed);
}

bool XmaDecoder::EnableContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  EnableContextNoNotify(context_id);
  NotifyWorker();
  return true;
}

bool XmaDecoder::DisableContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  const std::uint32_t word_idx = context_id >> 5U;
  const std::uint32_t bit_mask = 1U << (context_id & 31U);
  enabled_mask_[word_idx].fetch_and(~bit_mask, std::memory_order_release);
  contexts_[context_id].Disable();
  kicked_mask_[word_idx].fetch_and(~bit_mask, std::memory_order_release);
  return true;
}

bool XmaDecoder::ClearContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  const std::uint32_t word_idx = context_id >> 5U;
  const std::uint32_t bit_mask = 1U << (context_id & 31U);
  enabled_mask_[word_idx].fetch_and(~bit_mask, std::memory_order_release);
  contexts_[context_id].Clear();
  kicked_mask_[word_idx].fetch_and(~bit_mask, std::memory_order_release);
  return true;
}

bool XmaDecoder::ResetContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  contexts_[context_id].Reset();
  return true;
}

bool XmaDecoder::LockContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  contexts_[context_id].Lock();
  last_locked_context_.store(context_id, std::memory_order_release);
  return true;
}

bool XmaDecoder::TryLockContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  if (!contexts_[context_id].TryLock()) {
    return false;
  }
  last_locked_context_.store(context_id, std::memory_order_release);
  return true;
}

bool XmaDecoder::UnlockContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  // Pre-open FFmpeg codec context on the guest/control caller thread if format changed under lock
  // so WorkerThreadMain never opens AVCodecContext on the decode path ([KRN-NEW-06]).
  // Steady-state matching formats hit the lock-free PrepareCodec() fast path (0 mutexes).
  contexts_[context_id].PrepareCodec();
  contexts_[context_id].Unlock();
  if (!contexts_[context_id].is_enabled_atomic()) {
    return true;
  }
  return KickContext(context_id);
}

bool XmaDecoder::KickContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  KickContextNoNotify(context_id);
  NotifyWorker();
  return true;
}

void XmaDecoder::NotifyWorker() noexcept {
  // Dekker seq_cst fast path: when the worker thread is actively decoding 64+ voices, skip mutex
  // acquisition and condition-variable syscalls completely.
  kick_pending_atomic_.store(true, std::memory_order_seq_cst);
  if (!worker_waiting_.load(std::memory_order_seq_cst)) {
    notify_fast_paths_.fetch_add(1U, std::memory_order_relaxed);
    return;
  }
  {
    std::scoped_lock lock(worker_mutex_);
    kick_pending_ = true;
  }
  worker_cv_.notify_one();
}

XmaWorkResult XmaDecoder::ProcessContextInternal(std::uint32_t context_id, bool non_blocking,
                                                 std::uint32_t max_frames_override) {
  if (context_id >= max_xma_contexts) {
    return {};
  }
  const XmaWorkResult res = contexts_[context_id].Work(non_blocking, max_frames_override);
  if (res.lock_contended) {
    worker_lock_contention_skips_.fetch_add(1U, std::memory_order_relaxed);
    const std::uint32_t word_idx = context_id >> 5U;
    const std::uint32_t bit_mask = 1U << (context_id & 31U);
    kicked_mask_[word_idx].fetch_or(bit_mask, std::memory_order_release);
    return res;
  }
  if (res.packets_consumed > 0U) {
    total_packets_decoded_.fetch_add(res.packets_consumed, std::memory_order_relaxed);
  }
  if (res.frames_decoded > 0U) {
    total_frames_decoded_.fetch_add(res.frames_decoded, std::memory_order_relaxed);
  }
  if (res.subframes_written > 0U) {
    total_subframes_written_.fetch_add(res.subframes_written, std::memory_order_relaxed);
  }
  return res;
}

XmaWorkResult XmaDecoder::ProcessContext(std::uint32_t context_id) {
  return ProcessContextInternal(context_id, /*non_blocking=*/false);
}

std::uint32_t XmaDecoder::TickOnceInternal(bool non_blocking) {
  std::uint32_t contexts_processed = 0U;
  std::uint64_t batch_packets = 0U;
  std::uint64_t batch_frames = 0U;
  std::uint64_t batch_subframes = 0U;
  std::uint64_t batch_skips = 0U;

  // Count active voices across the 10-word enabled bitmask (0 heap allocs, < 5 ns).
  // When > 64 voices saturate concurrently on the worker thread, bound per-voice frame bursts to
  // 16 frames (enough to warm FFmpeg's 8-frame FIFO + fill all 31 output subframes) so no single
  // voice can starve the remaining 65..319 voices.
  std::uint32_t active_voices = 0U;
  if (non_blocking) {
    for (std::uint32_t w = 0U; w < xma_mmio_mask_word_count; ++w) {
      active_voices += static_cast<std::uint32_t>(
          std::popcount(enabled_mask_[w].load(std::memory_order_relaxed)));
    }
  }
  constexpr std::uint32_t high_voice_max_frames_per_tick = 16U;
  const std::uint32_t max_frames_budget =
      (non_blocking && active_voices > 64U) ? high_voice_max_frames_per_tick : 0U;

  // Rotate starting mask word AND bit offset across cycles so contexts 0..319 receive completely
  // fair round-robin service with zero head-of-line starvation under 128-320 voice saturation.
  const std::uint32_t start_word =
      rr_word_cursor_.fetch_add(1U, std::memory_order_relaxed) % xma_mmio_mask_word_count;
  const std::uint32_t bit_rot = rr_bit_cursor_.fetch_add(7U, std::memory_order_relaxed) & 31U;

  std::array<std::uint32_t, xma_mmio_mask_word_count> retry_mask{};
  bool has_retry = false;

  for (std::uint32_t step = 0U; step < xma_mmio_mask_word_count; ++step) {
    const std::uint32_t word_idx = (start_word + step) % xma_mmio_mask_word_count;
    const std::uint32_t kicked = kicked_mask_[word_idx].exchange(0U, std::memory_order_acq_rel);
    const std::uint32_t enabled = enabled_mask_[word_idx].load(std::memory_order_acquire);
    const std::uint32_t work_bits = kicked | enabled;
    if (work_bits == 0U) {
      continue;
    }

    const std::uint32_t base_id = word_idx * 32U;
    std::uint32_t rotated = std::rotr(work_bits, static_cast<int>(bit_rot));
    while (rotated != 0U) {
      const auto rbit = static_cast<std::uint32_t>(std::countr_zero(rotated));
      rotated &= (rotated - 1U);
      const std::uint32_t bit = (rbit + bit_rot) & 31U;
      const std::uint32_t ctx_id = base_id + bit;
      XmaContext& ctx = contexts_[ctx_id];
      if (!ctx.is_enabled_atomic() || ctx.is_locked()) {
        continue;
      }
      const XmaWorkResult res = ctx.Work(non_blocking, max_frames_budget);
      if (res.lock_contended) {
        retry_mask[word_idx] |= (1U << bit);
        has_retry = true;
        continue;
      }
      if (res.did_work) {
        ++contexts_processed;
      }
      batch_packets += res.packets_consumed;
      batch_frames += res.frames_decoded;
      batch_subframes += res.subframes_written;
    }
  }

  // Single fast end-of-cycle retry pass for any context whose per-context mutex was transiently
  // held by a guest control call (Disable/Reset/PrepareCodec), resolving collisions in microseconds
  // instead of waiting a full 2.67 ms cadence slice.
  if (has_retry && non_blocking) {
    for (std::uint32_t step = 0U; step < xma_mmio_mask_word_count; ++step) {
      const std::uint32_t word_idx = (start_word + step) % xma_mmio_mask_word_count;
      std::uint32_t bits = retry_mask[word_idx];
      if (bits == 0U) {
        continue;
      }
      const std::uint32_t base_id = word_idx * 32U;
      std::uint32_t still_contended = 0U;
      while (bits != 0U) {
        const auto bit = static_cast<std::uint32_t>(std::countr_zero(bits));
        bits &= (bits - 1U);
        const std::uint32_t ctx_id = base_id + bit;
        XmaContext& ctx = contexts_[ctx_id];
        if (!ctx.is_enabled_atomic() || ctx.is_locked()) {
          continue;
        }
        const XmaWorkResult res = ctx.Work(/*non_blocking=*/true, max_frames_budget);
        if (res.lock_contended) {
          still_contended |= (1U << bit);
          ++batch_skips;
          continue;
        }
        if (res.did_work) {
          ++contexts_processed;
        }
        batch_packets += res.packets_consumed;
        batch_frames += res.frames_decoded;
        batch_subframes += res.subframes_written;
      }
      if (still_contended != 0U) {
        kicked_mask_[word_idx].fetch_or(still_contended, std::memory_order_release);
      }
    }
  }

  // Commit aggregated telemetry counters in a single atomic RMW per counter instead of up to 960
  // RMWs/cycle across 320 voices.
  if (batch_packets > 0U) {
    total_packets_decoded_.fetch_add(batch_packets, std::memory_order_relaxed);
  }
  if (batch_frames > 0U) {
    total_frames_decoded_.fetch_add(batch_frames, std::memory_order_relaxed);
  }
  if (batch_subframes > 0U) {
    total_subframes_written_.fetch_add(batch_subframes, std::memory_order_relaxed);
  }
  if (batch_skips > 0U) {
    worker_lock_contention_skips_.fetch_add(batch_skips, std::memory_order_relaxed);
  }

  return contexts_processed;
}

std::uint32_t XmaDecoder::TickOnce() {
  return TickOnceInternal(/*non_blocking=*/false);
}

std::uint32_t XmaDecoder::HandleMmioRead32(std::uint32_t guest_address) const noexcept {
  if (guest_address < xma_mmio_base_addr ||
      guest_address >= (xma_mmio_base_addr + xma_mmio_region_size)) {
    return 0U;
  }
  const std::uint32_t offset = guest_address - xma_mmio_base_addr;

  if (offset == xma_mmio_context_array_ptr) {
    // Authentic Xbox 360 0x7FEA1800 (`ContextArrayAddress`): read via `lwbrx` (little-endian).
    return std::byteswap(context_array_phys_.load(std::memory_order_acquire));
  }

  if (offset == xma_mmio_hardware_control) {
    return hardware_control_reg_.load(std::memory_order_acquire);
  }

  if (offset == xma_mmio_current_context) {
    // Authentic Xbox 360 0x7FEA1818 (`CurrentContextIndex`, word 0x0606): rotating hardware
    // context ID [0..319] with bit 9 (0x200) clear, returned byte-swapped for PPC `lwbrx` so
    // retail lock-polling loops never see a permanently stuck context ID.
    const std::uint32_t cur =
        next_context_index_.fetch_add(1U, std::memory_order_acq_rel) % max_xma_contexts;
    current_context_index_.store(cur, std::memory_order_relaxed);
    return std::byteswap(cur);
  }

  if (offset == xma_mmio_next_context) {
    const std::uint32_t next =
        next_context_index_.load(std::memory_order_acquire) % max_xma_contexts;
    return std::byteswap(next);
  }

  if (offset >= xma_mmio_status_mask_base &&
      offset < (xma_mmio_status_mask_base + (xma_mmio_mask_word_count * 4U))) {
    const std::uint32_t word_idx = (offset - xma_mmio_status_mask_base) >> 2U;
    return std::byteswap(enabled_mask_[word_idx].load(std::memory_order_acquire));
  }

  if (offset >= xma_mmio_reg_window_base &&
      offset < (xma_mmio_reg_window_base + (xma_mmio_reg_window_words * 4U))) {
    const std::uint32_t reg_idx = (offset - xma_mmio_reg_window_base) >> 2U;
    return mmio_regs_[reg_idx].load(std::memory_order_acquire);
  }

  return 0U;
}

void XmaDecoder::HandleMmioWrite32(std::uint32_t guest_address, std::uint32_t value) noexcept {
  if (guest_address < xma_mmio_base_addr ||
      guest_address >= (xma_mmio_base_addr + xma_mmio_region_size)) {
    return;
  }
  const std::uint32_t offset = guest_address - xma_mmio_base_addr;

  if (offset == xma_mmio_context_array_ptr) {
    if (value == 0U) {
      SetContextArrayPtr(0U);
      return;
    }
    // Accept both host-endian physical-mirror VAs (e.g. `0xA0xxxxxx` from internal harnesses) and
    // authentic retail PPC `stwbrx` little-endian 29-bit physical addresses (< 512 MiB).
    const std::uint32_t le_val = std::byteswap(value);
    std::uint32_t target_va = value;
    if (!xello::memory::Memory::IsPhysicalMirrorAddress(value) || (value & 0x3FU) != 0U) {
      if (le_val < xello::memory::physical_ram_size && (le_val & 0x3FU) == 0U) {
        target_va = xello::memory::Memory::PhysicalToVirtualMirror(
            le_val, xello::memory::PhysicalMirror::kMirror64K);
      } else if (xello::memory::Memory::IsPhysicalMirrorAddress(le_val) && (le_val & 0x3FU) == 0U) {
        target_va = le_val;
      }
    }
    SetContextArrayPtr(target_va);
    return;
  }

  if (offset == xma_mmio_hardware_control) {
    hardware_control_reg_.store(value, std::memory_order_release);
    return;
  }

  if (offset == xma_mmio_next_context) {
    const std::uint32_t next = std::byteswap(value) % max_xma_contexts;
    next_context_index_.store(next, std::memory_order_release);
    return;
  }

  // Authentic 320-bit LE bitmask register banks (10 words x 32 bits, written via PPC `stwbrx`):
  // batch wakeups to 1 NotifyWorker() per 32-bit MMIO write instead of up to 32 wakeups.
  const auto apply_mask_bank = [](std::uint32_t word_idx, std::uint32_t mask, auto&& fn) {
    const std::uint32_t base_id = word_idx * 32U;
    std::uint32_t bits = mask;
    while (bits != 0U) {
      const auto bit = static_cast<std::uint32_t>(std::countr_zero(bits));
      fn(base_id + bit);
      bits &= (bits - 1U);
    }
  };

  // 0x1940..0x1964 (word 0x0650..0x0659): Context0Kick..Context9Kick (enable/unlock/kick).
  if (offset >= xma_mmio_kick_mask_base &&
      offset < (xma_mmio_kick_mask_base + (xma_mmio_mask_word_count * 4U))) {
    const std::uint32_t mask = std::byteswap(value);
    if (mask != 0U) {
      const std::uint32_t word_idx = (offset - xma_mmio_kick_mask_base) >> 2U;
      apply_mask_bank(word_idx, mask, [this](std::uint32_t id) {
        contexts_[id].Unlock();
        contexts_[id].PrepareAndEnable();
      });
      enabled_mask_[word_idx].fetch_or(mask, std::memory_order_release);
      kicked_mask_[word_idx].fetch_or(mask, std::memory_order_release);
      mmio_kicks_.fetch_add(static_cast<std::uint64_t>(std::popcount(mask)),
                            std::memory_order_relaxed);
      NotifyWorker();
    }
    return;
  }

  // 0x1A40..0x1A64 (word 0x0690..0x0699): Context0Lock..Context9Lock (lock/disable).
  if (offset >= xma_mmio_lock_mask_base &&
      offset < (xma_mmio_lock_mask_base + (xma_mmio_mask_word_count * 4U))) {
    const std::uint32_t mask = std::byteswap(value);
    if (mask != 0U) {
      const std::uint32_t word_idx = (offset - xma_mmio_lock_mask_base) >> 2U;
      enabled_mask_[word_idx].fetch_and(~mask, std::memory_order_release);
      apply_mask_bank(word_idx, mask, [this](std::uint32_t id) {
        contexts_[id].Lock();
        contexts_[id].Disable();
      });
      kicked_mask_[word_idx].fetch_and(~mask, std::memory_order_release);
    }
    return;
  }

  // 0x1A80..0x1AA4 (word 0x06A0..0x06A9): Context0Clear..Context9Clear (disable & reset
  // hardware internal decoder/error state without zeroing guest-owned RAM).
  if (offset >= xma_mmio_clear_mask_base &&
      offset < (xma_mmio_clear_mask_base + (xma_mmio_mask_word_count * 4U))) {
    const std::uint32_t mask = std::byteswap(value);
    if (mask != 0U) {
      const std::uint32_t word_idx = (offset - xma_mmio_clear_mask_base) >> 2U;
      enabled_mask_[word_idx].fetch_and(~mask, std::memory_order_release);
      apply_mask_bank(word_idx, mask, [this](std::uint32_t id) {
        contexts_[id].Unlock();
        contexts_[id].Disable();
        contexts_[id].Reset();
      });
      kicked_mask_[word_idx].fetch_and(~mask, std::memory_order_release);
    }
    return;
  }

  if (offset >= xma_mmio_reg_window_base &&
      offset < (xma_mmio_reg_window_base + (xma_mmio_reg_window_words * 4U))) {
    const std::uint32_t reg_idx = (offset - xma_mmio_reg_window_base) >> 2U;
    mmio_regs_[reg_idx].store(value, std::memory_order_release);
  }
}

XmaContext* XmaDecoder::context(std::uint32_t context_id) noexcept {
  return (context_id < max_xma_contexts) ? &contexts_[context_id] : nullptr;
}

const XmaContext* XmaDecoder::context(std::uint32_t context_id) const noexcept {
  return (context_id < max_xma_contexts) ? &contexts_[context_id] : nullptr;
}

XmaDecoderStats XmaDecoder::CaptureStats() const noexcept {
  XmaDecoderStats stats{};
  for (std::uint32_t i = 0U; i < max_xma_contexts; ++i) {
    if (contexts_[i].is_allocated()) {
      ++stats.contexts_allocated;
    }
    if (contexts_[i].is_enabled_atomic()) {
      ++stats.contexts_active;
    }
    if (contexts_[i].is_muted_error()) {
      ++stats.muted_contexts;
    }
  }
  stats.packets_decoded = total_packets_decoded_.load(std::memory_order_relaxed);
  stats.frames_decoded = total_frames_decoded_.load(std::memory_order_relaxed);
  stats.subframes_written = total_subframes_written_.load(std::memory_order_relaxed);
  stats.mmio_kicks = mmio_kicks_.load(std::memory_order_relaxed);
  stats.worker_cycles = worker_cycles_.load(std::memory_order_relaxed);
  stats.worker_lock_contention_skips =
      worker_lock_contention_skips_.load(std::memory_order_relaxed);
  stats.notify_fast_paths = notify_fast_paths_.load(std::memory_order_relaxed);
  stats.last_cycle_duration_us = last_cycle_duration_ns_.load(std::memory_order_relaxed) / 1000U;
  stats.max_cycle_duration_us = max_cycle_duration_ns_.load(std::memory_order_relaxed) / 1000U;
  stats.work_interval_active = work_interval_active_.load(std::memory_order_acquire);
  return stats;
}

void XmaDecoder::WorkerThreadMain() {
  // Intentionally stay on QOS_CLASS_USER_INTERACTIVE outside AudioWorkInterval / CoreAudio RT
  // os_workgroup_t: XmaDecoder acquires per-context mutexes, waits on condition variables, and
  // invokes libavcodec, which must never run inside a real-time audio workgroup ([KRN-NEW-06]).
  work_interval_active_.store(false, std::memory_order_release);
  const auto wait_slice = std::chrono::microseconds(config_.worker_cadence_us);

  for (;;) {
    if (stop_requested_atomic_.load(std::memory_order_acquire)) {
      break;
    }

    if (!kick_pending_atomic_.exchange(false, std::memory_order_seq_cst)) {
      std::unique_lock lock(worker_mutex_);
      worker_waiting_.store(true, std::memory_order_seq_cst);
      const bool already_kicked = kick_pending_atomic_.exchange(false, std::memory_order_seq_cst);
      if (!stop_requested_ && !kick_pending_ && !already_kicked) {
        (void)worker_cv_.wait_for(lock, wait_slice, [this]() {
          return stop_requested_ || kick_pending_ ||
                 kick_pending_atomic_.load(std::memory_order_acquire);
        });
      }
      worker_waiting_.store(false, std::memory_order_release);
      if (stop_requested_) {
        break;
      }
      kick_pending_ = false;
      kick_pending_atomic_.store(false, std::memory_order_seq_cst);
    }

    const std::uint64_t cycle_start_ns = xello::base::QueryHostUptimeNs();
    (void)TickOnceInternal(/*non_blocking=*/true);
    const std::uint64_t cycle_end_ns = xello::base::QueryHostUptimeNs();
    const std::uint64_t cycle_ns =
        (cycle_end_ns >= cycle_start_ns) ? (cycle_end_ns - cycle_start_ns) : 0U;
    last_cycle_duration_ns_.store(cycle_ns, std::memory_order_relaxed);
    UpdateAtomicMax(max_cycle_duration_ns_, cycle_ns);
    worker_cycles_.fetch_add(1U, std::memory_order_relaxed);
  }

  work_interval_active_.store(false, std::memory_order_release);
}

}  // namespace xello::apu
