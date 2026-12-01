// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/xma_decoder.h"

#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"

#include <AudioToolbox/AudioWorkInterval.h>
#include <chrono>
#include <mach/mach_time.h>
#include <os/clock.h>
#include <os/object.h>
#include <os/workgroup.h>
#include <system_error>

namespace xello::apu {

namespace {

[[nodiscard]] std::uint64_t NsToMachTicks(std::uint64_t ns,
                                          const mach_timebase_info_data_t& tb) noexcept {
  if (tb.numer == 0U || tb.denom == 0U) {
    return ns;
  }
  const __uint128_t scaled = (static_cast<__uint128_t>(ns) * tb.denom) / tb.numer;
  return static_cast<std::uint64_t>(scaled);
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
  last_locked_context_.store(max_xma_contexts, std::memory_order_release);
  total_packets_decoded_.store(0U, std::memory_order_relaxed);
  total_frames_decoded_.store(0U, std::memory_order_relaxed);
  total_subframes_written_.store(0U, std::memory_order_relaxed);
  mmio_kicks_.store(0U, std::memory_order_relaxed);
  worker_cycles_.store(0U, std::memory_order_relaxed);
  work_interval_active_.store(false, std::memory_order_release);

  for (auto& word : kicked_mask_) {
    word.store(0U, std::memory_order_relaxed);
  }
  for (std::uint32_t i = 0U; i < max_xma_contexts; ++i) {
    contexts_[i].Initialize(i, memory_, 0U);
  }

  // Create real-time macOS AudioWorkInterval for the dedicated XMA decode worker thread.
  os_workgroup_interval_t interval = AudioWorkIntervalCreate("com.xello.emulator.xma-decoder",
                                                             OS_CLOCK_MACH_ABSOLUTE_TIME, nullptr);
  if (interval != nullptr) {
    work_interval_ = static_cast<void*>(interval);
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

  // 2. Stop and join worker thread (leaves AudioWorkInterval cleanly before release).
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

  // 3. Clear all 320 contexts and release pre-allocated libavcodec/scratch resources.
  for (std::uint32_t i = 0U; i < max_xma_contexts; ++i) {
    contexts_[i].Initialize(i, nullptr, 0U);
  }

  // 4. Release retained os_workgroup_interval_t from AudioWorkIntervalCreate.
  if (work_interval_ != nullptr) {
    os_workgroup_cancel(static_cast<os_workgroup_t>(work_interval_));
    os_release(work_interval_);
    work_interval_ = nullptr;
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

bool XmaDecoder::EnableContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  // Pre-open FFmpeg codec context on the non-RT caller thread before waking the AudioWorkInterval
  // decode worker (HIGH-12).
  contexts_[context_id].PrepareCodec();
  contexts_[context_id].Enable();
  return KickContext(context_id);
}

bool XmaDecoder::DisableContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  contexts_[context_id].Disable();
  return true;
}

bool XmaDecoder::ClearContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  contexts_[context_id].Clear();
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
  contexts_[context_id].Unlock();
  return KickContext(context_id);
}

bool XmaDecoder::KickContext(std::uint32_t context_id) noexcept {
  if (context_id >= max_xma_contexts) {
    return false;
  }
  const std::uint32_t word_idx = context_id >> 5U;
  const std::uint32_t bit_mask = 1U << (context_id & 31U);
  kicked_mask_[word_idx].fetch_or(bit_mask, std::memory_order_release);
  mmio_kicks_.fetch_add(1U, std::memory_order_relaxed);
  NotifyWorker();
  return true;
}

void XmaDecoder::NotifyWorker() noexcept {
  {
    std::scoped_lock lock(worker_mutex_);
    kick_pending_ = true;
  }
  worker_cv_.notify_one();
}

XmaWorkResult XmaDecoder::ProcessContextInternal(std::uint32_t context_id, bool non_blocking) {
  if (context_id >= max_xma_contexts) {
    return {};
  }
  const XmaWorkResult res = contexts_[context_id].Work(non_blocking);
  if (res.lock_contended) {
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

  for (std::uint32_t word_idx = 0U; word_idx < xma_mmio_mask_word_count; ++word_idx) {
    const std::uint32_t kicked = kicked_mask_[word_idx].exchange(0U, std::memory_order_acq_rel);
    const std::uint32_t base_id = word_idx * 32U;

    for (std::uint32_t bit = 0U; bit < 32U; ++bit) {
      const std::uint32_t ctx_id = base_id + bit;
      const bool was_kicked = ((kicked >> bit) & 1U) != 0U;
      if ((was_kicked || contexts_[ctx_id].is_enabled_atomic()) && !contexts_[ctx_id].is_locked()) {
        const XmaWorkResult res = ProcessContextInternal(ctx_id, non_blocking);
        if (res.did_work) {
          ++contexts_processed;
        }
      }
    }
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
    return context_array_ptr_.load(std::memory_order_acquire);
  }

  if (offset == xma_mmio_lock_context) {
    const std::uint32_t last_id = last_locked_context_.load(std::memory_order_acquire);
    return (last_id < max_xma_contexts && contexts_[last_id].is_locked()) ? 1U : 0U;
  }

  if (offset >= xma_mmio_status_mask_base &&
      offset < (xma_mmio_status_mask_base + (xma_mmio_mask_word_count * 4U))) {
    const std::uint32_t word_idx = (offset - xma_mmio_status_mask_base) >> 2U;
    std::uint32_t mask = 0U;
    const std::uint32_t base_id = word_idx * 32U;
    for (std::uint32_t bit = 0U; bit < 32U; ++bit) {
      if (contexts_[base_id + bit].is_enabled_atomic()) {
        mask |= (1U << bit);
      }
    }
    return mask;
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
    SetContextArrayPtr(value);
    return;
  }
  if (offset == xma_mmio_kick_context) {
    (void)KickContext(value);
    return;
  }
  if (offset == xma_mmio_clear_context) {
    (void)ClearContext(value);
    return;
  }
  if (offset == xma_mmio_enable_context) {
    (void)EnableContext(value);
    return;
  }
  if (offset == xma_mmio_disable_context) {
    (void)DisableContext(value);
    return;
  }
  if (offset == xma_mmio_lock_context) {
    const std::uint32_t ctx_id = value & 0x1FFU;
    if ((value & 0x80000000U) != 0U) {
      (void)UnlockContext(ctx_id);
    } else {
      (void)LockContext(ctx_id);
    }
    return;
  }
  if (offset == xma_mmio_unlock_context) {
    const std::uint32_t ctx_id = value & 0x1FFU;
    (void)UnlockContext(ctx_id);
    return;
  }

  // 320-bit bitmask register banks (10 words x 32 bits).
  const auto apply_mask_bank = [value](std::uint32_t word_idx, auto&& fn) {
    const std::uint32_t base_id = word_idx * 32U;
    std::uint32_t bits = value;
    while (bits != 0U) {
      const auto bit = static_cast<std::uint32_t>(__builtin_ctz(bits));
      fn(base_id + bit);
      bits &= (bits - 1U);
    }
  };

  if (offset >= xma_mmio_enable_mask_base &&
      offset < (xma_mmio_enable_mask_base + (xma_mmio_mask_word_count * 4U))) {
    apply_mask_bank((offset - xma_mmio_enable_mask_base) >> 2U,
                    [this](std::uint32_t id) { (void)EnableContext(id); });
    return;
  }
  if (offset >= xma_mmio_disable_mask_base &&
      offset < (xma_mmio_disable_mask_base + (xma_mmio_mask_word_count * 4U))) {
    apply_mask_bank((offset - xma_mmio_disable_mask_base) >> 2U,
                    [this](std::uint32_t id) { (void)DisableContext(id); });
    return;
  }
  if (offset >= xma_mmio_clear_mask_base &&
      offset < (xma_mmio_clear_mask_base + (xma_mmio_mask_word_count * 4U))) {
    apply_mask_bank((offset - xma_mmio_clear_mask_base) >> 2U,
                    [this](std::uint32_t id) { (void)ClearContext(id); });
    return;
  }
  if (offset >= xma_mmio_kick_mask_base &&
      offset < (xma_mmio_kick_mask_base + (xma_mmio_mask_word_count * 4U))) {
    apply_mask_bank((offset - xma_mmio_kick_mask_base) >> 2U,
                    [this](std::uint32_t id) { (void)KickContext(id); });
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
  stats.work_interval_active = work_interval_active_.load(std::memory_order_acquire);
  return stats;
}

void XmaDecoder::WorkerThreadMain() {
  mach_timebase_info_data_t tb{};
  (void)mach_timebase_info(&tb);

  auto* interval = static_cast<os_workgroup_interval_t>(work_interval_);
  os_workgroup_join_token_s join_token{};
  bool joined_interval = false;

  if (interval != nullptr) {
    if (os_workgroup_join(static_cast<os_workgroup_t>(interval), &join_token) == 0) {
      joined_interval = true;
      work_interval_active_.store(true, std::memory_order_release);
    }
  }

  const std::uint64_t cadence_ns = static_cast<std::uint64_t>(config_.worker_cadence_us) * 1000ULL;
  const std::uint64_t deadline_delta_ticks = NsToMachTicks(cadence_ns, tb);
  const auto wait_slice = std::chrono::microseconds(config_.worker_cadence_us);

  for (;;) {
    {
      std::unique_lock lock(worker_mutex_);
      (void)worker_cv_.wait_for(lock, wait_slice,
                                [this]() { return stop_requested_ || kick_pending_; });
      if (stop_requested_) {
        break;
      }
      kick_pending_ = false;
    }

    bool interval_started = false;
    if (joined_interval) {
      const std::uint64_t start_ticks = mach_absolute_time();
      const std::uint64_t deadline_ticks =
          start_ticks + std::max<std::uint64_t>(1ULL, deadline_delta_ticks);
      interval_started =
          (os_workgroup_interval_start(interval, start_ticks, deadline_ticks, nullptr) == 0);
    }

    (void)TickOnceInternal(/*non_blocking=*/true);
    worker_cycles_.fetch_add(1U, std::memory_order_relaxed);

    if (interval_started) {
      (void)os_workgroup_interval_finish(interval, nullptr);
    }
  }

  work_interval_active_.store(false, std::memory_order_release);
  if (joined_interval) {
    os_workgroup_leave(static_cast<os_workgroup_t>(interval), &join_token);
  }
}

}  // namespace xello::apu
