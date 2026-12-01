// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xevent.h"

namespace xello::kernel {

XEvent::XEvent(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kEvent) {}

bool XEvent::Initialize(EventType event_type, bool initial_state) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  event_type_ = event_type;
  signaled_ = initial_state;
  pulse_tickets_ = 0U;
  pulse_waiters_remaining_ = 0U;
  if (signaled_) {
    coord.NotifyAllLocked();
  }
  return true;
}

std::int32_t XEvent::Set() {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::int32_t prev = signaled_ ? 1 : 0;
  (void)SignalForWaitLocked();
  return prev;
}

std::int32_t XEvent::Reset() {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::int32_t prev = signaled_ ? 1 : 0;
  signaled_ = false;
  pulse_tickets_ = 0U;
  pulse_waiters_remaining_ = 0U;
  return prev;
}

std::int32_t XEvent::Pulse() {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::int32_t prev = signaled_ ? 1 : 0;
  signaled_ = false;
  if (active_waiters_ > 0U) {
    ++pulse_epoch_;
    pulse_tickets_ = (event_type_ == EventType::kSynchronizationEvent) ? 1U : active_waiters_;
    pulse_waiters_remaining_ = active_waiters_;
    coord.NotifyAllLocked();
  } else {
    pulse_tickets_ = 0U;
    pulse_waiters_remaining_ = 0U;
  }
  return prev;
}

std::int32_t XEvent::QueryState() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return signaled_ ? 1 : 0;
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
  signaled_ = true;
  pulse_tickets_ = 0U;
  pulse_waiters_remaining_ = 0U;
  wait_coordinator().NotifyAllLocked();
  return x_status_success;
}

bool XEvent::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool entered_wait,
                              std::uint64_t wait_start_pulse_epoch) const noexcept {
  if (signaled_) {
    return true;
  }
  if (entered_wait && pulse_epoch_ != wait_start_pulse_epoch) {
    return pulse_tickets_ > 0U;
  }
  return false;
}

WaitAcquireResult XEvent::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/, bool entered_wait,
                                           std::uint64_t wait_start_pulse_epoch) noexcept {
  if (signaled_) {
    if (event_type_ == EventType::kSynchronizationEvent) {
      signaled_ = false;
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
