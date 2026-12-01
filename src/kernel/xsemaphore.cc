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
  std::scoped_lock lock(coord.mutex());
  count_ = initial_count;
  maximum_count_ = maximum_count;
  if (count_ > 0) {
    coord.NotifyAllLocked();
  }
  return true;
}

std::uint32_t XSemaphore::Release(std::int32_t release_count, std::int32_t* out_previous_count) {
  if (release_count <= 0) {
    return x_status_invalid_parameter;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  if (out_previous_count != nullptr) {
    *out_previous_count = count_;
  }
  const std::int64_t next = static_cast<std::int64_t>(count_) + release_count;
  if (next > maximum_count_) {
    return x_status_semaphore_limit_exceeded;
  }
  count_ = static_cast<std::int32_t>(next);
  coord.NotifyAllLocked();
  return x_status_success;
}

std::int32_t XSemaphore::current_count() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return count_;
}

std::uint32_t XSemaphore::SignalForWaitLocked() noexcept {
  const std::int64_t next = static_cast<std::int64_t>(count_) + 1;
  if (next > maximum_count_) {
    return x_status_semaphore_limit_exceeded;
  }
  count_ = static_cast<std::int32_t>(next);
  wait_coordinator().NotifyAllLocked();
  return x_status_success;
}

bool XSemaphore::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                                  std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return count_ > 0;
}

WaitAcquireResult XSemaphore::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                               bool /*entered_wait*/,
                                               std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  if (count_ <= 0) {
    return WaitAcquireResult::kNotSignaled;
  }
  --count_;
  return WaitAcquireResult::kAcquired;
}

}  // namespace xello::kernel
