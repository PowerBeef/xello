// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xmutant.h"

namespace xello::kernel {

namespace {

[[nodiscard]] std::uint64_t PackMutantLower(std::uint32_t owner, std::uint32_t recursion,
                                            bool abandoned) noexcept {
  // Constants match XObject::k_fast_mutant_* layout ([31:0]=owner, [46:32]=rec, [47]=abandoned).
  constexpr std::uint32_t k_rec_shift = 32U;
  constexpr std::uint32_t k_rec_overflow = 0x7FFFU;
  constexpr std::uint64_t k_abandoned_bit = 1ULL << 47U;
  const std::uint32_t packed_rec = (recursion >= k_rec_overflow) ? k_rec_overflow : recursion;
  return static_cast<std::uint64_t>(owner) |
         (static_cast<std::uint64_t>(packed_rec) << k_rec_shift) |
         (abandoned ? k_abandoned_bit : 0ULL);
}

}  // namespace

XMutant::XMutant(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kMutant) {}

bool XMutant::Initialize(bool initial_owner) {
  return InitializeWithOwner(initial_owner ? CurrentWaiterThreadId() : 0U, initial_owner ? 1U : 0U);
}

bool XMutant::InitializeWithOwner(std::uint32_t owner_thread_id, std::uint32_t recursion_count) {
  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    PinFastStateLocked();
    abandoned_ = false;
    if (owner_thread_id != 0U && recursion_count > 0U) {
      owner_thread_id_ = owner_thread_id;
      recursion_count_ = recursion_count;
    } else {
      owner_thread_id_ = 0U;
      recursion_count_ = 0U;
    }
    const std::uint64_t desired_lower = PackMutantLower(owner_thread_id_, recursion_count_, false);
    std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
    while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
    }
    SyncGuestSignalState(1 - static_cast<std::int32_t>(recursion_count_));
    if (recursion_count_ == 0U && HasWaitersLocked()) {
      (void)coord.WakeObjectLocked(this, 1U, &wake_batch);
    }
    UnpinFastStateLocked();
  }
  return true;
}

std::uint32_t XMutant::ReleaseMutant(std::uint32_t /*priority_increment*/, bool abandon,
                                     bool /*wait*/, std::int32_t* out_previous_count) {
  // Lock-free uncontended fast path when releasing (non-abandon) with zero waiters/inspectors
  // and no bound guest DISPATCHER_HEADER.
  if (!abandon && guest_object_ptr() == 0U) {
    const std::uint32_t caller_id = CurrentWaiterThreadId();
    std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
    while ((cur & k_fast_pin_mask) == 0ULL) {
      const auto owner = static_cast<std::uint32_t>(cur & k_fast_mutant_owner_mask);
      const auto rec =
          static_cast<std::uint32_t>((cur & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
      if (rec >= k_fast_mutant_rec_overflow) {
        break;
      }
      if (rec == 0U || owner != caller_id) {
        if (out_previous_count != nullptr) {
          *out_previous_count = 1 - static_cast<std::int32_t>(rec);
        }
        return x_status_mutant_not_owned;
      }
      const std::uint64_t desired = (rec == 1U) ? 0ULL : (cur - (1ULL << k_fast_mutant_rec_shift));
      if (fast_state_.compare_exchange_weak(cur, desired, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        if (out_previous_count != nullptr) {
          *out_previous_count = 1 - static_cast<std::int32_t>(rec);
        }
        return x_status_success;
      }
    }
  }

  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  std::uint32_t status = x_status_success;
  {
    std::scoped_lock lock(coord.mutex());
    PinFastStateLocked();

    const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
    const auto packed_rec =
        static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
    if (packed_rec < k_fast_mutant_rec_overflow) {
      owner_thread_id_ = static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
      recursion_count_ = packed_rec;
      abandoned_ = (snap & k_fast_mutant_abandoned_bit) != 0ULL;
    }

    const std::int32_t prev_signal_state = 1 - static_cast<std::int32_t>(recursion_count_);
    if (out_previous_count != nullptr) {
      *out_previous_count = prev_signal_state;
    }

    if (abandon) {
      if (recursion_count_ > 0U) {
        owner_thread_id_ = 0U;
        recursion_count_ = 0U;
        abandoned_ = true;
        const std::uint64_t desired_lower = PackMutantLower(0U, 0U, true);
        std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
        while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                                  std::memory_order_acq_rel,
                                                  std::memory_order_relaxed)) {
        }
        SyncGuestSignalState(1);
        if (HasWaitersLocked()) {
          (void)coord.WakeObjectLocked(this, 1U, &wake_batch);
        }
      }
      UnpinFastStateLocked();
      return x_status_success;
    }

    coord.SetActiveWakeBatchLocked(&wake_batch);
    status = SignalForWaitLocked();
    coord.SetActiveWakeBatchLocked(nullptr);
    UnpinFastStateLocked();
  }
  return status;
}

std::uint32_t XMutant::SignalForWaitLocked() noexcept {
  PinFastStateLocked();
  const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
  const auto packed_rec =
      static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
  if (packed_rec < k_fast_mutant_rec_overflow) {
    owner_thread_id_ = static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
    recursion_count_ = packed_rec;
    abandoned_ = (snap & k_fast_mutant_abandoned_bit) != 0ULL;
  }

  const std::uint32_t caller_id = CurrentWaiterThreadId();
  if (recursion_count_ == 0U || owner_thread_id_ != caller_id) {
    UnpinFastStateLocked();
    return x_status_mutant_not_owned;
  }

  --recursion_count_;
  if (recursion_count_ == 0U) {
    owner_thread_id_ = 0U;
  }
  const std::uint64_t desired_lower =
      PackMutantLower(owner_thread_id_, recursion_count_, abandoned_);
  std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
  while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
  }
  SyncGuestSignalState(1 - static_cast<std::int32_t>(recursion_count_));

  if (recursion_count_ == 0U && HasWaitersLocked()) {
    (void)wait_coordinator().WakeObjectUsingActiveBatchLocked(this, 1U);
  }
  UnpinFastStateLocked();
  return x_status_success;
}

void XMutant::AbandonByThread(std::uint32_t thread_id) {
  if (thread_id == 0U) {
    return;
  }
  // Lock-free pre-check avoids touching WaitCoordinator::mutex() for every unowned mutant on
  // thread exit.
  const std::uint64_t peek = fast_state_.load(std::memory_order_acquire);
  const auto peek_rec =
      static_cast<std::uint32_t>((peek & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
  const auto peek_owner = static_cast<std::uint32_t>(peek & k_fast_mutant_owner_mask);
  if (peek_rec == 0U || peek_owner != thread_id) {
    return;
  }

  WaitCoordinator& coord = wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  {
    std::scoped_lock lock(coord.mutex());
    PinFastStateLocked();
    const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
    const auto packed_rec =
        static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
    if (packed_rec < k_fast_mutant_rec_overflow) {
      owner_thread_id_ = static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
      recursion_count_ = packed_rec;
      abandoned_ = (snap & k_fast_mutant_abandoned_bit) != 0ULL;
    }
    if (recursion_count_ > 0U && owner_thread_id_ == thread_id) {
      owner_thread_id_ = 0U;
      recursion_count_ = 0U;
      abandoned_ = true;
      const std::uint64_t desired_lower = PackMutantLower(0U, 0U, true);
      std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
      while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                                std::memory_order_acq_rel,
                                                std::memory_order_relaxed)) {
      }
      SyncGuestSignalState(1);
      if (HasWaitersLocked()) {
        (void)coord.WakeObjectLocked(this, 1U, &wake_batch);
      }
    }
    UnpinFastStateLocked();
  }
}

void XMutant::QueryState(std::int32_t* out_current_count, bool* out_owned_by_caller,
                         bool* out_abandoned) const noexcept {
  const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
  const auto packed_rec =
      static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
  if (packed_rec < k_fast_mutant_rec_overflow) {
    const auto owner = static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
    const bool ab = (snap & k_fast_mutant_abandoned_bit) != 0ULL;
    const std::uint32_t caller_id = CurrentWaiterThreadId();
    if (out_current_count != nullptr) {
      *out_current_count = 1 - static_cast<std::int32_t>(packed_rec);
    }
    if (out_owned_by_caller != nullptr) {
      *out_owned_by_caller = (packed_rec > 0U && owner == caller_id);
    }
    if (out_abandoned != nullptr) {
      *out_abandoned = ab;
    }
    return;
  }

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
  const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
  return static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
}

std::uint32_t XMutant::recursion_count() const noexcept {
  const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
  const auto packed_rec =
      static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
  if (packed_rec < k_fast_mutant_rec_overflow) {
    return packed_rec;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return recursion_count_;
}

bool XMutant::is_abandoned() const noexcept {
  return (fast_state_.load(std::memory_order_acquire) & k_fast_mutant_abandoned_bit) != 0ULL;
}

bool XMutant::IsSignaledLocked(std::uint32_t waiter_thread_id, bool /*entered_wait*/,
                               std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
  const auto packed_rec =
      static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
  const auto owner = static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
  return packed_rec == 0U || owner == waiter_thread_id;
}

WaitAcquireResult XMutant::TryAcquireLocked(std::uint32_t waiter_thread_id, bool /*entered_wait*/,
                                            std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  const std::uint64_t snap = fast_state_.load(std::memory_order_acquire);
  const auto packed_rec =
      static_cast<std::uint32_t>((snap & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
  if (packed_rec < k_fast_mutant_rec_overflow) {
    owner_thread_id_ = static_cast<std::uint32_t>(snap & k_fast_mutant_owner_mask);
    recursion_count_ = packed_rec;
    abandoned_ = (snap & k_fast_mutant_abandoned_bit) != 0ULL;
  }

  if (recursion_count_ == 0U) {
    owner_thread_id_ = waiter_thread_id;
    recursion_count_ = 1U;
    const bool was_abandoned = abandoned_;
    abandoned_ = false;
    const std::uint64_t desired_lower = PackMutantLower(owner_thread_id_, recursion_count_, false);
    std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
    while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
    }
    SyncGuestSignalState(1 - static_cast<std::int32_t>(recursion_count_));
    return was_abandoned ? WaitAcquireResult::kAbandoned : WaitAcquireResult::kAcquired;
  }
  if (owner_thread_id_ == waiter_thread_id) {
    ++recursion_count_;
    const std::uint64_t desired_lower =
        PackMutantLower(owner_thread_id_, recursion_count_, abandoned_);
    std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
    while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed)) {
    }
    SyncGuestSignalState(1 - static_cast<std::int32_t>(recursion_count_));
    return WaitAcquireResult::kAcquired;
  }
  return WaitAcquireResult::kNotSignaled;
}

}  // namespace xello::kernel
