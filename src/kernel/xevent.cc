// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/kernel/xevent.h"

namespace xmetal::kernel {

XEvent::XEvent(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kEvent) {}

bool XEvent::Initialize(EventType event_type, bool initial_state) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  event_type_ = event_type;
  signaled_ = initial_state;
  pulse_tickets_ = 0U;
  if (signaled_) {
    coord.NotifyAllLocked();
  }
  return true;
}

std::int32_t XEvent::Set() {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::int32_t prev = signaled_ ? 1 : 0;
  signaled_ = true;
  pulse_tickets_ = 0U;
  coord.NotifyAllLocked();
  return prev;
}

std::int32_t XEvent::Reset() {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::int32_t prev = signaled_ ? 1 : 0;
  signaled_ = false;
  pulse_tickets_ = 0U;
  return prev;
}

std::int32_t XEvent::Pulse() {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::int32_t prev = signaled_ ? 1 : 0;
  signaled_ = false;
  if (active_waiters_ > 0U) {
    ++pulse_epoch_;
    if (event_type_ == EventType::kSynchronizationEvent) {
      pulse_tickets_ = 1U;
    }
    coord.NotifyAllLocked();
  } else {
    pulse_tickets_ = 0U;
  }
  return prev;
}

std::int32_t XEvent::QueryState() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return signaled_ ? 1 : 0;
}

bool XEvent::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool entered_wait,
                              std::uint64_t wait_start_pulse_epoch) const noexcept {
  if (signaled_) {
    return true;
  }
  if (entered_wait && pulse_epoch_ != wait_start_pulse_epoch) {
    if (event_type_ == EventType::kNotificationEvent) {
      return true;
    }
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
    if (event_type_ == EventType::kSynchronizationEvent) {
      if (pulse_tickets_ == 0U) {
        return WaitAcquireResult::kNotSignaled;
      }
      --pulse_tickets_;
    }
    return WaitAcquireResult::kAcquired;
  }
  return WaitAcquireResult::kNotSignaled;
}

}  // namespace xmetal::kernel
