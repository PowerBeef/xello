// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xmutant.h"

namespace xello::kernel {

XMutant::XMutant(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kMutant) {}

bool XMutant::Initialize(bool initial_owner) {
  return InitializeWithOwner(initial_owner ? CurrentWaiterThreadId() : 0U, initial_owner ? 1U : 0U);
}

bool XMutant::InitializeWithOwner(std::uint32_t owner_thread_id, std::uint32_t recursion_count) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  abandoned_ = false;
  if (owner_thread_id != 0U && recursion_count > 0U) {
    owner_thread_id_ = owner_thread_id;
    recursion_count_ = recursion_count;
  } else {
    owner_thread_id_ = 0U;
    recursion_count_ = 0U;
  }
  return true;
}

std::uint32_t XMutant::ReleaseMutant(std::uint32_t /*priority_increment*/, bool abandon,
                                     bool /*wait*/, std::int32_t* out_previous_count) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());

  const std::int32_t prev_signal_state = 1 - static_cast<std::int32_t>(recursion_count_);
  if (out_previous_count != nullptr) {
    *out_previous_count = prev_signal_state;
  }

  if (abandon) {
    if (recursion_count_ > 0U) {
      owner_thread_id_ = 0U;
      recursion_count_ = 0U;
      abandoned_ = true;
      coord.NotifyAllLocked();
    }
    return x_status_success;
  }

  return SignalForWaitLocked();
}

std::uint32_t XMutant::SignalForWaitLocked() noexcept {
  const std::uint32_t caller_id = CurrentWaiterThreadId();
  if (recursion_count_ == 0U || owner_thread_id_ != caller_id) {
    return x_status_mutant_not_owned;
  }

  --recursion_count_;
  if (recursion_count_ == 0U) {
    owner_thread_id_ = 0U;
    wait_coordinator().NotifyAllLocked();
  }
  return x_status_success;
}

void XMutant::AbandonByThread(std::uint32_t thread_id) {
  if (thread_id == 0U) {
    return;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  if (recursion_count_ > 0U && owner_thread_id_ == thread_id) {
    owner_thread_id_ = 0U;
    recursion_count_ = 0U;
    abandoned_ = true;
    coord.NotifyAllLocked();
  }
}

void XMutant::QueryState(std::int32_t* out_current_count, bool* out_owned_by_caller,
                         bool* out_abandoned) const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  const std::uint32_t caller_id = CurrentWaiterThreadId();
  if (out_current_count != nullptr) {
    *out_current_count = 1 - static_cast<std::int32_t>(recursion_count_);
  }
  if (out_owned_by_caller != nullptr) {
    *out_owned_by_caller = (recursion_count_ > 0U && owner_thread_id_ == caller_id);
  }
  if (out_abandoned != nullptr) {
    *out_abandoned = abandoned_;
  }
}

std::uint32_t XMutant::owner_thread_id() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return owner_thread_id_;
}

std::uint32_t XMutant::recursion_count() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return recursion_count_;
}

bool XMutant::is_abandoned() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return abandoned_;
}

bool XMutant::IsSignaledLocked(std::uint32_t waiter_thread_id, bool /*entered_wait*/,
                               std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return recursion_count_ == 0U || owner_thread_id_ == waiter_thread_id;
}

WaitAcquireResult XMutant::TryAcquireLocked(std::uint32_t waiter_thread_id, bool /*entered_wait*/,
                                            std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  if (recursion_count_ == 0U) {
    owner_thread_id_ = waiter_thread_id;
    recursion_count_ = 1U;
    const bool was_abandoned = abandoned_;
    abandoned_ = false;
    return was_abandoned ? WaitAcquireResult::kAbandoned : WaitAcquireResult::kAcquired;
  }
  if (owner_thread_id_ == waiter_thread_id) {
    ++recursion_count_;
    return WaitAcquireResult::kAcquired;
  }
  return WaitAcquireResult::kNotSignaled;
}

}  // namespace xello::kernel
