// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/kernel/xobject.h"

#include "xmetal/kernel/kernel_state.h"
#include "xmetal/kernel/xthread.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>

namespace xmetal::kernel {

namespace {

std::atomic<std::uint32_t> g_next_host_waiter_id{0xF0000001U};

}  // namespace

struct XObject::WaitRegistration {
  std::span<XObject* const> objects;
  bool active = false;

  explicit WaitRegistration(std::span<XObject* const> objs) noexcept : objects(objs) {}

  void BeginLocked() noexcept {
    if (active) {
      return;
    }
    for (XObject* obj : objects) {
      if (obj != nullptr) {
        obj->OnWaitBeginLocked();
      }
    }
    active = true;
  }

  void EndLocked() noexcept {
    if (!active) {
      return;
    }
    for (XObject* obj : objects) {
      if (obj != nullptr) {
        obj->OnWaitEndLocked();
      }
    }
    active = false;
  }

  ~WaitRegistration() noexcept { EndLocked(); }

  WaitRegistration(const WaitRegistration&) = delete;
  WaitRegistration& operator=(const WaitRegistration&) = delete;
};

// ============================================================================
// WaitCoordinator
// ============================================================================

WaitCoordinator& WaitCoordinator::Fallback() noexcept {
  static WaitCoordinator fallback_coordinator;
  return fallback_coordinator;
}

// ============================================================================
// XObject
// ============================================================================

XObject::XObject(KernelState* kernel_state, ObjectType type) noexcept
    : kernel_state_(kernel_state), type_(type) {}

XObject::~XObject() = default;

void XObject::Retain() noexcept {
  pointer_ref_count_.fetch_add(1, std::memory_order_relaxed);
}

bool XObject::TryRetain() noexcept {
  std::int32_t count = pointer_ref_count_.load(std::memory_order_acquire);
  while (count > 0) {
    if (pointer_ref_count_.compare_exchange_weak(count, count + 1, std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void XObject::Release() noexcept {
  if (pointer_ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete this;
  }
}

void XObject::RetainHandle() noexcept {
  handle_ref_count_.fetch_add(1, std::memory_order_relaxed);
  Retain();
}

void XObject::ReleaseHandle() noexcept {
  const std::int32_t prev = handle_ref_count_.fetch_sub(1, std::memory_order_acq_rel);
  if (prev == 1) {
    OnAllHandlesClosed();
  }
  Release();
}

WaitCoordinator& XObject::wait_coordinator() const noexcept {
  if (kernel_state_ != nullptr) {
    return kernel_state_->wait_coordinator();
  }
  return WaitCoordinator::Fallback();
}

std::string XObject::name() const {
  std::scoped_lock lock(name_mutex_);
  return name_;
}

void XObject::set_name(std::string name) {
  std::scoped_lock lock(name_mutex_);
  name_ = std::move(name);
}

std::uint32_t XObject::CurrentWaiterThreadId() noexcept {
  if (XThread* current = XThread::GetCurrentThread(); current != nullptr) {
    return current->thread_id();
  }
  thread_local const std::uint32_t host_waiter_id =
      g_next_host_waiter_id.fetch_add(1U, std::memory_order_relaxed);
  return host_waiter_id;
}

bool XObject::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                               std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return true;
}

WaitAcquireResult XObject::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                            bool /*entered_wait*/,
                                            std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  return WaitAcquireResult::kAcquired;
}

bool XObject::IsSignaled() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return IsSignaledLocked(CurrentWaiterThreadId(), /*entered_wait=*/false, 0U);
}

std::uint32_t XObject::Wait(std::optional<std::uint64_t> timeout_ns, bool alertable) {
  XObject* single = this;
  return WaitMultiple(std::span<XObject* const>(&single, 1U), /*wait_all=*/false, timeout_ns,
                      alertable);
}

std::uint32_t XObject::WaitMultiple(std::span<XObject* const> objects, bool wait_all,
                                    std::optional<std::uint64_t> timeout_ns, bool alertable) {
  if (objects.empty() || objects.size() > max_wait_objects) {
    return x_status_invalid_parameter;
  }

  for (std::size_t i = 0U; i < objects.size(); ++i) {
    if (objects[i] == nullptr || !objects[i]->IsWaitable()) {
      return x_status_invalid_parameter;
    }
    if (wait_all) {
      for (std::size_t j = i + 1U; j < objects.size(); ++j) {
        if (objects[i] == objects[j]) {
          return x_status_invalid_parameter;
        }
      }
    }
  }

  WaitCoordinator& coord = objects[0]->wait_coordinator();
  XThread* current_thread = XThread::GetCurrentThread();
  const std::uint32_t waiter_id = CurrentWaiterThreadId();

  const bool has_timeout = timeout_ns.has_value();
  const bool poll_only = has_timeout && (*timeout_ns == 0ULL);
  const auto deadline =
      (has_timeout && !poll_only)
          ? (std::chrono::steady_clock::now() + std::chrono::nanoseconds(*timeout_ns))
          : std::chrono::steady_clock::time_point{};

  std::array<std::uint64_t, max_wait_objects> start_pulse_epochs{};

  const auto is_guest_terminating = [current_thread]() noexcept {
    if (current_thread == nullptr) {
      return false;
    }
    if (current_thread->IsTerminationRequested()) {
      return true;
    }
    const KernelState* ks = current_thread->kernel_state();
    return ks != nullptr && (ks->IsTitleTerminationRequested() || ks->IsShuttingDown());
  };

  std::unique_lock lock(coord.mutex());
  WaitRegistration reg(objects);
  bool entered_wait = false;

  while (true) {
    // 1. Alertable wait: deliver queued APCs or return STATUS_ALERTED immediately.
    if (alertable && current_thread != nullptr) {
      if (current_thread->HasPendingApcsLocked()) {
        reg.EndLocked();
        lock.unlock();
        (void)current_thread->DeliverPendingApcs();
        return x_status_user_apc;
      }
      if (current_thread->ConsumeAlertedLocked()) {
        return x_status_alerted;
      }
    }

    // 2. Clean cancellation when KernelState::Shutdown() / RequestTitleTermination() /
    //    Terminate() wakes a waiting guest thread.
    if (is_guest_terminating()) {
      return x_status_cancelled;
    }

    // 3. Evaluate object readiness atomically under WaitCoordinator::mutex().
    if (!wait_all) {
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        if (objects[i]->IsSignaledLocked(waiter_id, entered_wait, start_pulse_epochs[i])) {
          const WaitAcquireResult acq =
              objects[i]->TryAcquireLocked(waiter_id, entered_wait, start_pulse_epochs[i]);
          if (acq == WaitAcquireResult::kAbandoned) {
            return x_status_abandoned_wait_0 + static_cast<std::uint32_t>(i);
          }
          if (acq == WaitAcquireResult::kAcquired) {
            return x_status_wait_0 + static_cast<std::uint32_t>(i);
          }
        }
      }
    } else {
      bool all_ready = true;
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        if (!objects[i]->IsSignaledLocked(waiter_id, entered_wait, start_pulse_epochs[i])) {
          all_ready = false;
          break;
        }
      }
      if (all_ready) {
        bool any_abandoned = false;
        for (std::size_t i = 0U; i < objects.size(); ++i) {
          const WaitAcquireResult acq =
              objects[i]->TryAcquireLocked(waiter_id, entered_wait, start_pulse_epochs[i]);
          if (acq == WaitAcquireResult::kAbandoned) {
            any_abandoned = true;
          }
        }
        return any_abandoned ? x_status_abandoned_wait_0 : x_status_wait_0;
      }
    }

    // 4. Non-blocking poll or expired deadline.
    if (poll_only) {
      return x_status_timeout;
    }
    if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
      return x_status_timeout;
    }

    // 5. Register as an active waiter on first block so XEvent::Pulse() sees us cleanly.
    if (!entered_wait) {
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        start_pulse_epochs[i] = objects[i]->PulseEpochLocked();
      }
      reg.BeginLocked();
      entered_wait = true;
    }

    const std::uint64_t seen_epoch = coord.epoch_locked();
    const auto wake_pred = [&]() noexcept {
      return coord.epoch_locked() != seen_epoch || is_guest_terminating();
    };

    if (has_timeout) {
      (void)coord.cv().wait_until(lock, deadline, wake_pred);
    } else {
      coord.cv().wait(lock, wake_pred);
    }
  }
}

}  // namespace xmetal::kernel
