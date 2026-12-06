// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <chrono>
#include <mach/mach_time.h>
#include <system_error>
#include <utility>

namespace xello::gpu {

namespace {

constexpr std::uint32_t max_ring_buffer_log2_size = 27U;
constexpr std::uint32_t min_vblank_interval_us = 100U;

bool CanWriteGuestWord(const xello::memory::Memory& memory, std::uint32_t guest_addr,
                       std::uint32_t* out_resolved_addr) noexcept {
  if (!memory.IsInitialized() || guest_addr == 0U || guest_addr > 0xFFFFFFFCU) {
    return false;
  }

  if (xello::memory::Memory::IsPhysicalMirrorAddress(guest_addr)) {
    *out_resolved_addr = guest_addr;
    return true;
  }

  // Check if guest_addr points to an allocated writable virtual page (both start and end bytes).
  const auto& shadow = memory.shadow_page_table();
  const auto first_entry = shadow.LoadAddress(guest_addr);
  const auto last_entry = shadow.LoadAddress(guest_addr + 3U);
  if (first_entry.IsAllocated() && first_entry.IsWritable() && !first_entry.IsGuard() &&
      last_entry.IsAllocated() && last_entry.IsWritable() && !last_entry.IsGuard()) {
    *out_resolved_addr = guest_addr;
    return true;
  }

  // Xbox 360 VdEnableRingBufferRPtrWriteBack typically passes a raw 29-bit physical address
  // (< 512 MiB) obtained from MmGetPhysicalAddress(). Route to the 0xA0000000 physical mirror so
  // both physical-backing readers and guest mirror reads observe the BE writeback safely.
  if (guest_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
    *out_resolved_addr = xello::memory::Memory::PhysicalToVirtualMirror(
        guest_addr, xello::memory::PhysicalMirror::kMirror64K);
    return true;
  }

  return false;
}

}  // namespace

NullGraphicsSystem::NullGraphicsSystem(NullGraphicsConfig config) noexcept : config_(config) {
  if (config_.vblank_interval_us < min_vblank_interval_us) {
    config_.vblank_interval_us = min_vblank_interval_us;
  }
}

NullGraphicsSystem::~NullGraphicsSystem() {
  Shutdown();
}

bool NullGraphicsSystem::Initialize(xello::memory::Memory* memory) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  {
    std::scoped_lock lock(state_mutex_);
    memory_ = memory;
    gpu_write_back_ptr_ = 0U;
    rb_base_ = 0U;
    rb_log2_size_ = 0U;
    rptr_writeback_ptr_ = 0U;
    rptr_writeback_block_log2_ = 0U;
    write_pointer_.store(0U, std::memory_order_relaxed);
    read_pointer_.store(0U, std::memory_order_relaxed);
    last_swap_info_ = SwapEventInfo{};
    last_swap_surface_ = SwapSurfaceInfo{};
    swap_count_.store(0U, std::memory_order_relaxed);
    vblank_count_.store(0U, std::memory_order_relaxed);
  }

  initialized_.store(true, std::memory_order_release);

  if (config_.enable_vblank_thread) {
    StartVBlankThread();
  }
  return true;
}

void NullGraphicsSystem::Shutdown() {
  StopVBlankThread();
  initialized_.store(false, std::memory_order_release);

  {
    VBlankCallback cleared_cb;
    std::scoped_lock cb_lock(callback_mutex_);
    cleared_cb = std::move(interrupt_callback_);
  }

  std::scoped_lock state_lock(state_mutex_);
  memory_ = nullptr;
  rptr_writeback_ptr_ = 0U;
  rptr_writeback_block_log2_ = 0U;
}

bool NullGraphicsSystem::InitializeEngines(std::uint32_t gpu_write_back_ptr, std::uint32_t rb_base,
                                           std::uint32_t rb_log2_size) {
  if (!InitializeRingBuffer(rb_base, rb_log2_size)) {
    return false;
  }

  std::scoped_lock lock(state_mutex_);
  gpu_write_back_ptr_ = gpu_write_back_ptr;
  return true;
}

bool NullGraphicsSystem::InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  if (rb_log2_size > max_ring_buffer_log2_size) {
    return false;
  }

  std::scoped_lock lock(state_mutex_);
  rb_base_ = rb_base;
  rb_log2_size_ = rb_log2_size;
  write_pointer_.store(0U, std::memory_order_release);
  read_pointer_.store(0U, std::memory_order_release);
  WriteBackReadPointerLocked(0U);
  return true;
}

void NullGraphicsSystem::EnableReadPointerWriteBack(std::uint32_t ptr,
                                                    std::uint32_t block_size_log2) {
  std::scoped_lock lock(state_mutex_);
  rptr_writeback_ptr_ = ptr;
  rptr_writeback_block_log2_ = block_size_log2;
  WriteBackReadPointerLocked(read_pointer_.load(std::memory_order_acquire));
}

void NullGraphicsSystem::UpdateWritePointer(std::uint32_t wptr) {
  std::scoped_lock lock(state_mutex_);
  write_pointer_.store(wptr, std::memory_order_release);
  // Immediately consume all ring-buffer packets so guest spin-waits on rptr never hang.
  read_pointer_.store(wptr, std::memory_order_release);
  WriteBackReadPointerLocked(wptr);
}

std::uint32_t NullGraphicsSystem::GetReadPointer() const noexcept {
  return read_pointer_.load(std::memory_order_acquire);
}

SwapEventInfo NullGraphicsSystem::Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                                       std::uint32_t height) {
  return SwapSurface(SwapSurfaceInfo{
      .frontbuffer_ptr = frontbuffer_ptr,
      .width = width,
      .height = height,
      .fetch_words = {},
      .has_fetch = false,
  });
}

SwapEventInfo NullGraphicsSystem::SwapSurface(const SwapSurfaceInfo& surface) {
  const std::uint64_t next_count = swap_count_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const SwapEventInfo info{
      .frontbuffer_ptr = surface.frontbuffer_ptr,
      .frontbuffer_width = surface.width,
      .frontbuffer_height = surface.height,
      .swap_count = next_count,
      .timestamp_ns = xello::base::QueryHostUptimeNs(),
  };

  {
    std::scoped_lock lock(state_mutex_);
    last_swap_info_ = info;
    last_swap_surface_ = surface;
  }
  return info;
}

SwapEventInfo NullGraphicsSystem::LastSwapInfo() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return last_swap_info_;
}

SwapSurfaceInfo NullGraphicsSystem::LastSwapSurfaceInfo() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return last_swap_surface_;
}

DisplayMode NullGraphicsSystem::GetCurrentDisplayMode() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return display_mode_;
}

void NullGraphicsSystem::SetDisplayMode(const DisplayMode& mode) {
  std::scoped_lock lock(state_mutex_);
  display_mode_ = mode;
}

void NullGraphicsSystem::SetInterruptCallback(VBlankCallback cb) {
  std::scoped_lock lock(callback_mutex_);
  interrupt_callback_ = std::move(cb);
}

void NullGraphicsSystem::SetActiveTitleId(std::uint32_t title_id) {
  active_title_id_.store(title_id, std::memory_order_release);
}

std::uint32_t NullGraphicsSystem::ActiveTitleId() const noexcept {
  return active_title_id_.load(std::memory_order_acquire);
}

void NullGraphicsSystem::SetResolutionScale(std::uint32_t scale) noexcept {
  resolution_scale_.store(std::clamp<std::uint32_t>(scale, 1U, 3U), std::memory_order_release);
}

std::uint32_t NullGraphicsSystem::GetResolutionScale() const noexcept {
  return resolution_scale_.load(std::memory_order_acquire);
}

std::uint64_t NullGraphicsSystem::swap_count() const noexcept {
  return swap_count_.load(std::memory_order_acquire);
}

std::uint64_t NullGraphicsSystem::vblank_count() const noexcept {
  return vblank_count_.load(std::memory_order_acquire);
}

std::string_view NullGraphicsSystem::BackendName() const noexcept {
  return "null";
}

void NullGraphicsSystem::StartVBlankThread() {
  std::scoped_lock lock(vblank_mutex_);
  if (vblank_running_) {
    return;
  }
  vblank_stop_requested_ = false;
  vblank_running_ = true;
  vblank_thread_ = xello::base::SpawnThread(xello::base::ThreadRole::kGpuCommand,
                                            "xello-null-vblank", [this]() { VBlankThreadMain(); });
}

void NullGraphicsSystem::StopVBlankThread() noexcept {
  std::thread thread_to_join;
  {
    std::scoped_lock lock(vblank_mutex_);
    if (!vblank_running_ && !vblank_thread_.joinable()) {
      return;
    }
    vblank_stop_requested_ = true;
    thread_to_join = std::move(vblank_thread_);
    vblank_running_ = false;
  }
  vblank_cv_.notify_all();

  if (thread_to_join.joinable()) {
    try {
      thread_to_join.join();
    } catch (const std::system_error& err) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "NullGraphicsSystem: failed to join VBlank thread: {}", err.what());
    }
  }
}

void NullGraphicsSystem::TriggerVBlank() {
  vblank_count_.fetch_add(1U, std::memory_order_acq_rel);

  VBlankCallback cb;
  {
    std::scoped_lock lock(callback_mutex_);
    cb = interrupt_callback_;
  }
  if (cb) {
    cb(config_.vblank_source, config_.vblank_cpu);
  }
}

bool NullGraphicsSystem::IsVBlankThreadRunning() const noexcept {
  std::scoped_lock lock(vblank_mutex_);
  return vblank_running_;
}

std::uint32_t NullGraphicsSystem::gpu_write_back_ptr() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return gpu_write_back_ptr_;
}

std::uint32_t NullGraphicsSystem::ring_buffer_base() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return rb_base_;
}

std::uint32_t NullGraphicsSystem::ring_buffer_log2_size() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return rb_log2_size_;
}

std::uint32_t NullGraphicsSystem::read_pointer_writeback_ptr() const noexcept {
  std::scoped_lock lock(state_mutex_);
  return rptr_writeback_ptr_;
}

void NullGraphicsSystem::WriteBackReadPointerLocked(std::uint32_t rptr) noexcept {
  if (memory_ == nullptr || rptr_writeback_ptr_ == 0U) {
    return;
  }

  std::uint32_t resolved_addr = 0U;
  if (!CanWriteGuestWord(*memory_, rptr_writeback_ptr_, &resolved_addr)) {
    return;
  }
  memory_->Write<std::uint32_t>(resolved_addr, rptr);
}

void NullGraphicsSystem::VBlankThreadMain() {
  mach_timebase_info_data_t tb{};
  (void)::mach_timebase_info(&tb);
  if (tb.numer == 0U || tb.denom == 0U) {
    tb.numer = 1U;
    tb.denom = 1U;
  }

  const auto ns_to_mach = [tb](std::uint64_t ns) noexcept -> std::uint64_t {
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(ns) * tb.denom) / tb.numer);
  };
  const auto mach_to_ns = [tb](std::uint64_t ticks) noexcept -> std::uint64_t {
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(ticks) * tb.numer) / tb.denom);
  };

  const std::uint64_t interval_ns =
      static_cast<std::uint64_t>(config_.vblank_interval_us) * 1000ULL;
  const std::uint64_t interval_mach = std::max<std::uint64_t>(1ULL, ns_to_mach(interval_ns));
  const std::uint64_t fine_window_mach = ns_to_mach(1'500'000ULL);    // 1.5 ms
  const std::uint64_t coarse_margin_mach = ns_to_mach(1'000'000ULL);  // 1.0 ms

  std::uint64_t next_tick_mach = ::mach_absolute_time() + interval_mach;

  for (;;) {
    {
      std::unique_lock lock(vblank_mutex_);
      if (vblank_stop_requested_) {
        return;
      }
      const std::uint64_t now_mach = ::mach_absolute_time();
      if (next_tick_mach > now_mach + fine_window_mach) {
        const std::uint64_t coarse_ticks = (next_tick_mach - coarse_margin_mach) - now_mach;
        const std::uint64_t coarse_ns = mach_to_ns(coarse_ticks);
        const auto coarse_deadline = std::chrono::steady_clock::now() +
                                     std::chrono::nanoseconds(static_cast<std::int64_t>(coarse_ns));
        if (vblank_cv_.wait_until(lock, coarse_deadline,
                                  [this]() { return vblank_stop_requested_; })) {
          return;
        }
      }
    }

    const std::uint64_t now_after_coarse = ::mach_absolute_time();
    if (next_tick_mach > now_after_coarse) {
      (void)::mach_wait_until(next_tick_mach);
    }

    {
      std::scoped_lock lock(vblank_mutex_);
      if (vblank_stop_requested_) {
        return;
      }
    }

    TriggerVBlank();

    const std::uint64_t after_tick = ::mach_absolute_time();
    next_tick_mach += interval_mach;
    if (after_tick > next_tick_mach + (interval_mach * 2ULL)) {
      next_tick_mach = after_tick + interval_mach;
    }
  }
}

}  // namespace xello::gpu
