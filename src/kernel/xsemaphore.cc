// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xsemaphore.h"

namespace xello::kernel {

XSemaphore::XSemaphore(KernelState* kernel_state) noexcept
    : XObject(kernel_state, ObjectType::kSemaphore) {}

bool XSemaphore::Initialize(std::int32_t initial_count, std::int32_t maximum_count) {
  if (maximum_count <= 0 || initial_count < 0 || initial_count > maximum_count) {
    return false;
  }
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    count_ = initial_count;
    maximum_count_ = maximum_count;
    const std::uint64_t desired_lower =
        k_fast_sem_init_bit | static_cast<std::uint64_t>(static_cast<std::uint32_t>(initial_count));
    std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
    while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
    }
    SyncGuestSignalState(initial_count);
    if (initial_count > 0 && HasWaitersLocked()) {
      (void)coord.WakeObjectLocked(this, static_cast<std::uint32_t>(initial_count), &wake_batch);
    }
  }
  return true;
}

std::uint32_t XSemaphore::Release(std::int32_t release_count, std::int32_t* out_previous_count) {
  if (release_count <= 0) {
    return x_status_invalid_parameter;
  }

  // Lock-free uncontended fast path (zero mutexes, zero wakeups when slow_pins == 0) when not
  // bound to a guest DISPATCHER_HEADER.
  if (guest_object_ptr() == 0U) {
    std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
    while ((cur & k_fast_sem_init_bit) != 0ULL && (cur & k_fast_pin_mask) == 0ULL) {
      const auto cur_count = static_cast<std::int32_t>(cur & k_fast_sem_count_mask);
      const std::int64_t next = static_cast<std::int64_t>(cur_count) + release_count;
      if (next > maximum_count_) {
        if (out_previous_count != nullptr) {
          *out_previous_count = cur_count;
        }
        return x_status_semaphore_limit_exceeded;
      }
      const std::uint64_t desired = (cur & ~k_fast_sem_count_mask) |
                                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(next));
      if (fast_state_.compare_exchange_weak(cur, desired, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        if (out_previous_count != nullptr) {
          *out_previous_count = cur_count;
        }
        return x_status_success;
      }
    }
  }

  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    std::uint64_t locked_cur = fast_state_.load(std::memory_order_acquire);
    while (true) {
      const std::int32_t cur_count =
          ((locked_cur & k_fast_sem_init_bit) != 0ULL)
              ? static_cast<std::int32_t>(locked_cur & k_fast_sem_count_mask)
              : count_;
      if (out_previous_count != nullptr) {
        *out_previous_count = cur_count;
      }
      const std::int64_t next = static_cast<std::int64_t>(cur_count) + release_count;
      if (next > maximum_count_) {
        return x_status_semaphore_limit_exceeded;
      }
      const std::uint64_t desired = (locked_cur & ~k_fast_sem_count_mask) |
                                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(next));
      if (fast_state_.compare_exchange_weak(locked_cur, desired, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        count_ = static_cast<std::int32_t>(next);
        SyncGuestSignalState(count_);
        break;
      }
    }
    if (HasWaitersLocked()) {
      (void)coord.WakeObjectLocked(this, static_cast<std::uint32_t>(release_count), &wake_batch);
    }
  }
  return x_status_success;
}

std::int32_t XSemaphore::current_count() const noexcept {
  const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
  if ((cur & k_fast_sem_init_bit) != 0ULL) {
    return static_cast<std::int32_t>(cur & k_fast_sem_count_mask);
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return count_;
}

std::uint32_t XSemaphore::SignalForWaitLocked() noexcept {
  std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
  while (true) {
    const std::int32_t cur_count = ((cur & k_fast_sem_init_bit) != 0ULL)
                                       ? static_cast<std::int32_t>(cur & k_fast_sem_count_mask)
                                       : count_;
    const std::int64_t next = static_cast<std::int64_t>(cur_count) + 1;
    if (next > maximum_count_) {
      return x_status_semaphore_limit_exceeded;
    }
    const std::uint64_t desired = (cur & ~k_fast_sem_count_mask) |
                                  static_cast<std::uint64_t>(static_cast<std::uint32_t>(next));
    if (fast_state_.compare_exchange_weak(cur, desired, std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
      count_ = static_cast<std::int32_t>(next);
      SyncGuestSignalState(count_);
      break;
    }
  }
  if (HasWaitersLocked()) {
    (void)wait_coordinator().WakeObjectUsingActiveBatchLocked(this, 1U);
  }
  return x_status_success;
}

bool XSemaphore::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                                  std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
  if ((cur & k_fast_sem_init_bit) != 0ULL) {
    return (cur & k_fast_sem_count_mask) > 0ULL;
  }
  return count_ > 0;
}

WaitAcquireResult XSemaphore::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                               bool /*entered_wait*/,
                                               std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
  if ((cur & k_fast_sem_init_bit) != 0ULL) {
    while (true) {
      const auto cur_count = static_cast<std::uint32_t>(cur & k_fast_sem_count_mask);
      if (cur_count == 0U) {
        return WaitAcquireResult::kNotSignaled;
      }
      if (fast_state_.compare_exchange_weak(cur, cur - 1ULL, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        count_ = static_cast<std::int32_t>(cur_count - 1U);
        SyncGuestSignalState(count_);
        return WaitAcquireResult::kAcquired;
      }
    }
  }
  if (count_ <= 0) {
    return WaitAcquireResult::kNotSignaled;
  }
  --count_;
  SyncGuestSignalState(count_);
  return WaitAcquireResult::kAcquired;
}

}  // namespace xello::kernel
