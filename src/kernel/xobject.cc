// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xobject.h"

#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xthread.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <utility>

namespace xello::kernel {

namespace {

std::atomic<std::uint32_t> g_next_host_waiter_id{0xF0000001U};

[[nodiscard]] std::chrono::steady_clock::time_point ComputeSafeDeadline(
    std::uint64_t timeout_ns) noexcept {
  const auto now = std::chrono::steady_clock::now();
  // Cap relative wait duration at 1 year so steady_clock + delta and Darwin pthread_cond_timedwait
  // never overflow signed 64-bit nanoseconds or Y2038 timespec bounds.
  constexpr std::uint64_t max_safe_ns = 365ULL * 24ULL * 3600ULL * 1'000'000'000ULL;
  const auto max_delta = std::chrono::steady_clock::time_point::max() - now;
  const auto max_delta_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(max_delta).count());
  const std::uint64_t clamped_ns = std::min({timeout_ns, max_safe_ns, max_delta_ns});
  return now + std::chrono::nanoseconds(static_cast<std::int64_t>(clamped_ns));
}

}  // namespace

struct XObject::WaitRegistration {
  std::span<XObject* const> objects;
  std::array<std::uint64_t, max_wait_objects> start_pulse_epochs{};
  bool active = false;

  explicit WaitRegistration(std::span<XObject* const> objs) noexcept : objects(objs) {}

  void BeginLocked() noexcept {
    if (active) {
      return;
    }
    for (std::size_t i = 0U; i < objects.size(); ++i) {
      if (objects[i] != nullptr) {
        start_pulse_epochs[i] = objects[i]->PulseEpochLocked();
        objects[i]->OnWaitBeginLocked();
      }
    }
    active = true;
  }

  void RefreshPulseEpochsLocked() noexcept {
    if (!active) {
      return;
    }
    for (std::size_t i = 0U; i < objects.size(); ++i) {
      if (objects[i] != nullptr) {
        objects[i]->OnWaitPulseMissedLocked(start_pulse_epochs[i]);
        start_pulse_epochs[i] = objects[i]->PulseEpochLocked();
      }
    }
  }

  void MarkAcquiredLocked(std::size_t index) noexcept {
    if (active && index < objects.size() && objects[index] != nullptr) {
      start_pulse_epochs[index] = objects[index]->PulseEpochLocked();
    }
  }

  void EndLocked() noexcept {
    if (!active) {
      return;
    }
    for (std::size_t i = 0U; i < objects.size(); ++i) {
      if (objects[i] != nullptr) {
        objects[i]->OnWaitPulseMissedLocked(start_pulse_epochs[i]);
        objects[i]->OnWaitEndLocked();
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
  handle_ref_count_.fetch_add(1, std::memory_order_seq_cst);
  Retain();
}

void XObject::ReleaseHandle() noexcept {
  const std::int32_t prev = handle_ref_count_.fetch_sub(1, std::memory_order_seq_cst);
  if (prev == 1) {
    OnAllHandlesClosed();
  }
  Release();
}

void XObject::RetainPointerReference() noexcept {
  guest_pointer_ref_count_.fetch_add(1, std::memory_order_seq_cst);
  Retain();
}

bool XObject::ReleasePointerReference() noexcept {
  std::int32_t cur = guest_pointer_ref_count_.load(std::memory_order_seq_cst);
  while (cur > 0) {
    if (guest_pointer_ref_count_.compare_exchange_weak(cur, cur - 1, std::memory_order_seq_cst,
                                                       std::memory_order_seq_cst)) {
      if (cur == 1) {
        OnPointerReferencesZero();
      }
      Release();
      return true;
    }
  }
  return false;
}

void XObject::DrainGuestPointerReferencesForShutdown() noexcept {
  const std::int32_t leaked = guest_pointer_ref_count_.exchange(0, std::memory_order_seq_cst);
  for (std::int32_t i = 0; i < leaked; ++i) {
    Release();
  }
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

std::uint32_t XObject::Wait(std::optional<std::uint64_t> timeout_ns, bool alertable,
                            std::uint8_t wait_mode) {
  XObject* single = this;
  return WaitMultiple(std::span<XObject* const>(&single, 1U), /*wait_all=*/false, timeout_ns,
                      alertable, wait_mode);
}

std::uint32_t XObject::WaitMultiple(std::span<XObject* const> objects, bool wait_all,
                                    std::optional<std::uint64_t> timeout_ns, bool alertable,
                                    std::uint8_t wait_mode) {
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
  std::unique_lock lock(coord.mutex());
  return WaitMultipleLocked(lock, coord, objects, wait_all, timeout_ns, alertable, wait_mode);
}

std::uint32_t XObject::SignalAndWait(XObject* signal_object, XObject* wait_object,
                                     std::optional<std::uint64_t> timeout_ns, bool alertable,
                                     std::uint8_t wait_mode) {
  if (signal_object == nullptr || wait_object == nullptr || !wait_object->IsWaitable()) {
    return x_status_invalid_parameter;
  }

  WaitCoordinator& sig_coord = signal_object->wait_coordinator();
  WaitCoordinator& wait_coord = wait_object->wait_coordinator();
  XObject* wait_single = wait_object;
  const std::span<XObject* const> wait_span(&wait_single, 1U);

  if (&sig_coord == &wait_coord) {
    std::unique_lock lock(wait_coord.mutex());
    // Pre-register waiter BEFORE signaling under the shared WaitCoordinator lock so a woken peer
    // thread calling Pulse()/Set() (even across a subsequent kernel APC delivery unlock) can never
    // observe active_waiters_ == 0 and lose the wakeup.
    WaitRegistration reg(wait_span);
    reg.BeginLocked();
    const std::uint32_t sig_status = signal_object->SignalForWaitLocked();
    if (sig_status != x_status_success) {
      reg.EndLocked();
      return sig_status;
    }
    return WaitMultipleLocked(lock, wait_coord, wait_span, /*wait_all=*/false, timeout_ns,
                              alertable, wait_mode, &reg);
  }

  std::unique_lock wait_lock(wait_coord.mutex());
  WaitRegistration reg(wait_span);
  reg.BeginLocked();
  wait_lock.unlock();

  std::uint32_t sig_status = x_status_success;
  {
    std::scoped_lock sig_lock(sig_coord.mutex());
    sig_status = signal_object->SignalForWaitLocked();
  }

  wait_lock.lock();
  if (sig_status != x_status_success) {
    reg.EndLocked();
    return sig_status;
  }
  return WaitMultipleLocked(wait_lock, wait_coord, wait_span, /*wait_all=*/false, timeout_ns,
                            alertable, wait_mode, &reg);
}

std::uint32_t XObject::WaitMultipleLocked(std::unique_lock<std::mutex>& lock,
                                          WaitCoordinator& coord, std::span<XObject* const> objects,
                                          bool wait_all, std::optional<std::uint64_t> timeout_ns,
                                          bool alertable, std::uint8_t wait_mode,
                                          WaitRegistration* pre_registered) {
  XThread* current_thread = XThread::GetCurrentThread();
  const std::uint32_t waiter_id = CurrentWaiterThreadId();
  const bool deliver_user_apcs = alertable && (wait_mode != 0U);

  const bool has_timeout = timeout_ns.has_value();
  const bool poll_only = has_timeout && (*timeout_ns == 0ULL);
  const auto deadline = (has_timeout && !poll_only) ? ComputeSafeDeadline(*timeout_ns)
                                                    : std::chrono::steady_clock::time_point{};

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

  WaitRegistration local_reg(objects);
  WaitRegistration& reg = (pre_registered != nullptr) ? *pre_registered : local_reg;
  bool entered_wait = reg.active;

  while (true) {
    // 1. Strict NT APC gating (`[KRN-NEW-04]`):
    //    - Special Kernel APCs (`apc_mode == 0 && routine == 0`) execute at PASSIVE_LEVEL even
    //      inside `KeEnterCriticalRegion()` (`kernel_apc_disable_ > 0`) as long as
    //      `special_apc_disable_ == 0`, without aborting the wait with STATUS_USER_APC and while
    //      preserving `reg` registration so no concurrent Pulse() is dropped across unlock.
    //    - Normal Kernel APCs (`apc_mode == 0 && routine != 0`) execute at PASSIVE_LEVEL when
    //      `kernel_apc_disable_ == 0 && special_apc_disable_ == 0`.
    //    - User APCs (`apc_mode != 0`) execute ONLY on alertable waits outside critical regions
    //      and return STATUS_USER_APC.
    if (current_thread != nullptr) {
      if (current_thread->HasDeliverableKernelApcsLocked()) {
        lock.unlock();
        try {
          (void)current_thread->DeliverPendingApcs(/*include_user_apcs=*/false);
          lock.lock();
        } catch (...) {
          lock.lock();
          reg.EndLocked();
          throw;
        }
        continue;
      }
      if (deliver_user_apcs && current_thread->HasDeliverableUserApcsLocked()) {
        reg.EndLocked();
        lock.unlock();
        (void)current_thread->DeliverPendingApcs(/*include_user_apcs=*/true);
        return x_status_user_apc;
      }
    }
    if (alertable && current_thread != nullptr && current_thread->ConsumeAlertedLocked()) {
      return x_status_alerted;
    }

    // 2. Clean cancellation when KernelState::Shutdown() / RequestTitleTermination() /
    //    Terminate() wakes a waiting guest thread.
    if (is_guest_terminating()) {
      return x_status_cancelled;
    }

    // 3. Evaluate object readiness atomically under WaitCoordinator::mutex().
    if (!wait_all) {
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        if (objects[i]->IsSignaledLocked(waiter_id, entered_wait, reg.start_pulse_epochs[i])) {
          const WaitAcquireResult acq =
              objects[i]->TryAcquireLocked(waiter_id, entered_wait, reg.start_pulse_epochs[i]);
          if (acq == WaitAcquireResult::kAbandoned) {
            reg.MarkAcquiredLocked(i);
            return x_status_abandoned_wait_0 + static_cast<std::uint32_t>(i);
          }
          if (acq == WaitAcquireResult::kAcquired) {
            reg.MarkAcquiredLocked(i);
            return x_status_wait_0 + static_cast<std::uint32_t>(i);
          }
        }
      }
    } else {
      bool all_ready = true;
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        if (!objects[i]->IsSignaledLocked(waiter_id, entered_wait, reg.start_pulse_epochs[i])) {
          all_ready = false;
          break;
        }
      }
      if (all_ready) {
        bool any_abandoned = false;
        for (std::size_t i = 0U; i < objects.size(); ++i) {
          const WaitAcquireResult acq =
              objects[i]->TryAcquireLocked(waiter_id, entered_wait, reg.start_pulse_epochs[i]);
          reg.MarkAcquiredLocked(i);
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

    // 5. Register as an active waiter on first block, or expire any observed pulses before
    //    re-sleeping so a failed WaitAll never leaks stale pulse tickets across future wakeups.
    if (!entered_wait) {
      reg.BeginLocked();
      entered_wait = true;
    } else {
      reg.RefreshPulseEpochsLocked();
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

}  // namespace xello::kernel
