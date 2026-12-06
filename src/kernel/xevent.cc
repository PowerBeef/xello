// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xevent.h"

#include <limits>

namespace xello::kernel {

XEvent::XEvent(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kEvent) {}

bool XEvent::Initialize(EventType event_type, bool initial_state) {
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    event_type_ = event_type;
    signaled_ = initial_state;
    pulse_tickets_ = 0U;
    pulse_waiters_remaining_ = 0U;

    const std::uint64_t desired_lower =
        k_fast_init_bit |
        ((event_type == EventType::kNotificationEvent) ? k_fast_manual_reset_bit : 0ULL) |
        (initial_state ? k_fast_signaled_bit : 0ULL);
    std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
    while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
    }
    SyncGuestSignalState(initial_state ? 1 : 0);

    if (initial_state && HasWaitersLocked()) {
      const std::uint32_t max_wake = (event_type_ == EventType::kNotificationEvent)
                                         ? std::numeric_limits<std::uint32_t>::max()
                                         : 1U;
      (void)coord.WakeObjectLocked(this, max_wake, &wake_batch);
    }
  }
  return true;
}

std::int32_t XEvent::Set() {
  // Lock-free zero-broadcast fast path when initialized, uncontended (zero waiters & zero
  // active WaitMultiple / SignalAndWait inspectors), and not bound to a guest DISPATCHER_HEADER.
  if (guest_object_ptr() == 0U) {
    std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
    while ((cur & k_fast_init_bit) != 0ULL && (cur & k_fast_pin_mask) == 0ULL) {
      if ((cur & k_fast_signaled_bit) != 0ULL) {
        return 1;
      }
      if (fast_state_.compare_exchange_weak(cur, cur | k_fast_signaled_bit,
                                            std::memory_order_acq_rel, std::memory_order_acquire)) {
        return 0;
      }
    }
  }

  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  std::int32_t prev = 0;
  {
    std::scoped_lock lock(coord.mutex());
    const std::uint64_t prev_raw =
        fast_state_.fetch_or(k_fast_signaled_bit, std::memory_order_acq_rel);
    prev = ((prev_raw & k_fast_signaled_bit) != 0ULL) ? 1 : 0;
    signaled_ = true;
    SyncGuestSignalState(1);
    pulse_tickets_ = 0U;
    pulse_waiters_remaining_ = 0U;
    if (HasWaitersLocked()) {
      const std::uint32_t max_wake = (event_type_ == EventType::kNotificationEvent)
                                         ? std::numeric_limits<std::uint32_t>::max()
                                         : 1U;
      (void)coord.WakeObjectLocked(this, max_wake, &wake_batch);
    }
  }
  return prev;
}

std::int32_t XEvent::Reset() {
  // Lock-free uncontended fast path (zero mutexes) when not bound to a guest DISPATCHER_HEADER.
  if (guest_object_ptr() == 0U) {
    std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
    while ((cur & k_fast_init_bit) != 0ULL && (cur & k_fast_pin_mask) == 0ULL) {
      if ((cur & k_fast_signaled_bit) == 0ULL) {
        return 0;
      }
      if (fast_state_.compare_exchange_weak(cur, cur & ~k_fast_signaled_bit,
                                            std::memory_order_acq_rel, std::memory_order_acquire)) {
        return 1;
      }
    }
  }

  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::uint64_t prev_raw =
      fast_state_.fetch_and(~k_fast_signaled_bit, std::memory_order_acq_rel);
  const std::int32_t prev = ((prev_raw & k_fast_signaled_bit) != 0ULL) ? 1 : 0;
  signaled_ = false;
  SyncGuestSignalState(0);
  pulse_tickets_ = 0U;
  pulse_waiters_remaining_ = 0U;
  return prev;
}

std::int32_t XEvent::Pulse() {
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  std::int32_t prev = 0;
  {
    std::scoped_lock lock(coord.mutex());
    const std::uint64_t prev_raw =
        fast_state_.fetch_and(~k_fast_signaled_bit, std::memory_order_acq_rel);
    prev = ((prev_raw & k_fast_signaled_bit) != 0ULL) ? 1 : 0;
    signaled_ = false;
    SyncGuestSignalState(0);
    if (active_waiters_ > 0U) {
      ++pulse_epoch_;
      pulse_tickets_ = (event_type_ == EventType::kSynchronizationEvent) ? 1U : active_waiters_;
      pulse_waiters_remaining_ = active_waiters_;
      // Wake only waiters on THIS event so all active waiters observe pulse_epoch_ cleanly.
      (void)coord.WakeObjectLocked(this, std::numeric_limits<std::uint32_t>::max(), &wake_batch);
    } else {
      pulse_tickets_ = 0U;
      pulse_waiters_remaining_ = 0U;
    }
  }
  return prev;
}

std::int32_t XEvent::QueryState() const noexcept {
  const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
  if ((cur & k_fast_init_bit) != 0ULL) {
    return ((cur & k_fast_signaled_bit) != 0ULL) ? 1 : 0;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return ((fast_state_.load(std::memory_order_acquire) & k_fast_signaled_bit) != 0ULL || signaled_)
             ? 1
             : 0;
}

void XEvent::OnWaitPulseMissedLocked(std::uint64_t wait_start_pulse_epoch) noexcept {
  if (wait_start_pulse_epoch < pulse_epoch_ && pulse_waiters_remaining_ > 0U) {
    --pulse_waiters_remaining_;
    if (pulse_waiters_remaining_ == 0U) {
      pulse_tickets_ = 0U;
    }
  }
}

void XEvent::OnWaitEndLocked() noexcept {
  if (active_waiters_ > 0U) {
    --active_waiters_;
  }
  if (active_waiters_ == 0U) {
    pulse_tickets_ = 0U;
    pulse_waiters_remaining_ = 0U;
  }
}

std::uint32_t XEvent::SignalForWaitLocked() noexcept {
  (void)fast_state_.fetch_or(k_fast_signaled_bit, std::memory_order_acq_rel);
  signaled_ = true;
  SyncGuestSignalState(1);
  pulse_tickets_ = 0U;
  pulse_waiters_remaining_ = 0U;
  if (HasWaitersLocked()) {
    const std::uint32_t max_wake = (event_type_ == EventType::kNotificationEvent)
                                       ? std::numeric_limits<std::uint32_t>::max()
                                       : 1U;
    (void)wait_coordinator().WakeObjectUsingActiveBatchLocked(this, max_wake);
  }
  return x_status_success;
}

bool XEvent::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool entered_wait,
                              std::uint64_t wait_start_pulse_epoch) const noexcept {
  if ((fast_state_.load(std::memory_order_acquire) & k_fast_signaled_bit) != 0ULL) {
    return true;
  }
  if (entered_wait && pulse_epoch_ != wait_start_pulse_epoch) {
    return pulse_tickets_ > 0U;
  }
  return false;
}

WaitAcquireResult XEvent::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/, bool entered_wait,
                                           std::uint64_t wait_start_pulse_epoch) noexcept {
  if ((fast_state_.load(std::memory_order_acquire) & k_fast_signaled_bit) != 0ULL) {
    if (event_type_ == EventType::kSynchronizationEvent) {
      (void)fast_state_.fetch_and(~k_fast_signaled_bit, std::memory_order_acq_rel);
      signaled_ = false;
      SyncGuestSignalState(0);
    }
    return WaitAcquireResult::kAcquired;
  }
  if (entered_wait && pulse_epoch_ != wait_start_pulse_epoch) {
    if (pulse_tickets_ == 0U) {
      return WaitAcquireResult::kNotSignaled;
    }
    --pulse_tickets_;
    if (pulse_waiters_remaining_ > 0U) {
      --pulse_waiters_remaining_;
      if (pulse_waiters_remaining_ == 0U) {
        pulse_tickets_ = 0U;
      }
    }
    return WaitAcquireResult::kAcquired;
  }
  return WaitAcquireResult::kNotSignaled;
}

}  // namespace xello::kernel
