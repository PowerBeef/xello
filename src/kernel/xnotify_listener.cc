// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xnotify_listener.h"

#include "xello/kernel/kernel_state.h"

namespace xello::kernel {

XNotifyListener::XNotifyListener(KernelState* kernel_state) noexcept
    : XObject(kernel_state, ObjectType::kNotifyListener) {}

XNotifyListener::~XNotifyListener() {
  UnregisterFromKernel();
}

bool XNotifyListener::Initialize(std::uint64_t mask, std::uint32_t max_version) {
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    mask_ = mask;
    max_version_ = max_version;
    notifications_.clear();
  }
  if (kernel_state_ != nullptr && !registered_.exchange(true, std::memory_order_acq_rel)) {
    kernel_state_->RegisterNotifyListener(this);
  }
  return true;
}

bool XNotifyListener::EnqueueNotification(std::uint32_t id, std::uint32_t data) {
  if (!MatchesMask(id)) {
    return false;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  notifications_.push_back(XNotification{.id = id, .data = data});
  coord.NotifyAllLocked();
  return true;
}

bool XNotifyListener::DequeueNotification(std::uint32_t* out_id, std::uint32_t* out_data) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  if (notifications_.empty()) {
    return false;
  }
  const XNotification front = notifications_.front();
  notifications_.pop_front();
  if (out_id != nullptr) {
    *out_id = front.id;
  }
  if (out_data != nullptr) {
    *out_data = front.data;
  }
  return true;
}

bool XNotifyListener::DequeueNotificationById(std::uint32_t id, std::uint32_t* out_data) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  for (auto it = notifications_.begin(); it != notifications_.end(); ++it) {
    if (it->id == id) {
      if (out_data != nullptr) {
        *out_data = it->data;
      }
      notifications_.erase(it);
      return true;
    }
  }
  return false;
}

bool XNotifyListener::IsSignaled() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return !notifications_.empty();
}

std::size_t XNotifyListener::PendingCount() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return notifications_.size();
}

void XNotifyListener::OnAllHandlesClosed() {
  UnregisterFromKernel();
}

void XNotifyListener::UnregisterFromKernel() {
  if (registered_.exchange(false, std::memory_order_acq_rel) && kernel_state_ != nullptr) {
    kernel_state_->UnregisterNotifyListener(this);
  }
}

bool XNotifyListener::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                                       std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return !notifications_.empty();
}

WaitAcquireResult XNotifyListener::TryAcquireLocked(
    std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
    std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  return notifications_.empty() ? WaitAcquireResult::kNotSignaled : WaitAcquireResult::kAcquired;
}

}  // namespace xello::kernel
