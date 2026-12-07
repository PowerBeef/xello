// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xtimer.h"

#include "xello/base/clock.h"
#include "xello/base/threading.h"
#include "xello/kernel/kernel_state.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace xello::kernel {

namespace {

[[nodiscard]] std::chrono::steady_clock::time_point ComputeNtDueTime(
    std::int64_t due_time_100ns) noexcept {
  const auto now = std::chrono::steady_clock::now();
  if (due_time_100ns == 0) {
    return now;
  }

  // Clamp relative/future delays at 1 year (well within signed 64-bit ns and Darwin timespec
  // limits) using unsigned arithmetic so due_time_100ns == INT64_MIN never triggers signed
  // overflow UB or wraps negative.
  constexpr std::uint64_t max_safe_ns = 365ULL * 24ULL * 3600ULL * 1'000'000'000ULL;
  constexpr std::uint64_t max_safe_100ns = max_safe_ns / 100ULL;

  std::uint64_t delay_ns = 0ULL;
  if (due_time_100ns < 0) {
    const std::uint64_t rel_100ns = 0ULL - static_cast<std::uint64_t>(due_time_100ns);
    delay_ns = (rel_100ns >= max_safe_100ns) ? max_safe_ns : (rel_100ns * 100ULL);
  } else {
    const std::uint64_t now_filetime = base::QueryGuestSystemTime();
    const auto target_filetime = static_cast<std::uint64_t>(due_time_100ns);
    if (target_filetime > now_filetime) {
      const std::uint64_t delta_100ns = target_filetime - now_filetime;
      delay_ns = (delta_100ns >= max_safe_100ns) ? max_safe_ns : (delta_100ns * 100ULL);
    }
  }

  const auto max_delta = std::chrono::steady_clock::time_point::max() - now;
  const auto max_delta_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(max_delta).count());
  const std::uint64_t clamped_ns = std::min(delay_ns, max_delta_ns);
  return now + std::chrono::nanoseconds(static_cast<std::int64_t>(clamped_ns));
}

}  // namespace

// ============================================================================
// TimerWheel
// ============================================================================

TimerWheel::~TimerWheel() {
  Shutdown();
}

void TimerWheel::Start() {
  std::scoped_lock lock(mutex_);
  if (running_) {
    return;
  }
  stop_requested_ = false;
  running_ = true;
  worker_ = base::SpawnThread(base::ThreadRole::kGuestCpu, "xello-timer-wheel",
                              [this]() { WorkerLoop(); });
}

void TimerWheel::Shutdown() {
  std::thread to_join;
  std::vector<ScheduledEntry> drained;
  {
    std::scoped_lock lock(mutex_);
    if (!running_ && !worker_.joinable()) {
      drained.swap(entries_);
    } else {
      stop_requested_ = true;
      running_ = false;
      drained.swap(entries_);
      to_join = std::move(worker_);
    }
  }
  cv_.notify_all();
  if (to_join.joinable()) {
    to_join.join();
  }
  drained.clear();
}

bool TimerWheel::IsRunning() const noexcept {
  std::scoped_lock lock(mutex_);
  return running_;
}

void TimerWheel::Schedule(XTimer* timer, std::chrono::steady_clock::time_point due_time,
                          std::uint64_t token) {
  ObjectRef<XTimer> prev = ScheduleReplacing(timer, due_time, token);
  prev.Reset();
}

void TimerWheel::Cancel(const XTimer* timer) {
  ObjectRef<XTimer> removed = CancelAndDetach(timer);
  removed.Reset();
}

ObjectRef<XTimer> TimerWheel::ScheduleReplacing(XTimer* timer,
                                                std::chrono::steady_clock::time_point due_time,
                                                std::uint64_t token) {
  if (timer == nullptr) {
    return {};
  }
  ObjectRef<XTimer> prev;
  bool scheduled = false;
  {
    std::scoped_lock lock(mutex_);
    if (!running_ || stop_requested_) {
      return {};
    }
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->timer.Get() == timer) {
        prev = std::move(it->timer);
        entries_.erase(it);
        break;
      }
    }
    entries_.push_back(ScheduledEntry{
        .due_time = due_time,
        .timer = RetainObject(timer),
        .token = token,
    });
    scheduled = true;
  }
  if (scheduled) {
    cv_.notify_all();
  }
  return prev;
}

ObjectRef<XTimer> TimerWheel::CancelAndDetach(const XTimer* timer) {
  if (timer == nullptr) {
    return {};
  }
  ObjectRef<XTimer> removed;
  {
    std::scoped_lock lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->timer.Get() == timer) {
        removed = std::move(it->timer);
        entries_.erase(it);
        break;
      }
    }
  }
  return removed;
}

std::size_t TimerWheel::PendingTimerCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return entries_.size();
}

void TimerWheel::WorkerLoop() {
  while (true) {
    ScheduledEntry due_entry{};
    bool has_due = false;

    {
      std::unique_lock lock(mutex_);
      while (!stop_requested_) {
        if (entries_.empty()) {
          cv_.wait(lock, [this]() { return stop_requested_ || !entries_.empty(); });
          continue;
        }

        auto earliest_it = std::ranges::min_element(
            entries_, [](const ScheduledEntry& a, const ScheduledEntry& b) {
              return a.due_time < b.due_time;
            });

        const auto now = std::chrono::steady_clock::now();
        if (earliest_it->due_time <= now) {
          due_entry = std::move(*earliest_it);
          entries_.erase(earliest_it);
          has_due = true;
          break;
        }

        const auto next_deadline = earliest_it->due_time;
        (void)cv_.wait_until(lock, next_deadline);
      }

      if (stop_requested_) {
        return;
      }
    }

    if (has_due && due_entry.timer) {
      due_entry.timer->OnTimerFired(due_entry.token, due_entry.due_time);
    }
  }
}

// ============================================================================
// XTimer
// ============================================================================

XTimer::XTimer(KernelState* kernel_state) noexcept : XObject(kernel_state, ObjectType::kTimer) {}

XTimer::~XTimer() {
  (void)Cancel();
}

TimerWheel* XTimer::ResolveTimerWheel() const noexcept {
  if (timer_wheel_ != nullptr) {
    return timer_wheel_;
  }
  if (kernel_state_ != nullptr) {
    return &kernel_state_->timer_wheel();
  }
  return nullptr;
}

bool XTimer::Initialize(TimerType timer_type, TimerWheel* timer_wheel) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  timer_type_ = timer_type;
  timer_wheel_ = timer_wheel;
  signaled_ = false;
  const std::uint64_t desired_lower =
      k_fast_init_bit |
      ((timer_type == TimerType::kNotificationTimer) ? k_fast_manual_reset_bit : 0ULL);
  std::uint64_t cur = fast_state_.load(std::memory_order_relaxed);
  while (!fast_state_.compare_exchange_weak(cur, (cur & k_fast_pin_mask) | desired_lower,
                                            std::memory_order_acq_rel, std::memory_order_relaxed)) {
  }
  SyncGuestSignalState(0);
  armed_ = false;
  due_time_ = {};
  period_ms_ = 0U;
  dpc_routine_ = 0U;
  dpc_context_ = 0U;
  dpc_arg1_ = 0U;
  dpc_arg2_ = 0U;
  dpc_arg3_ = 0U;
  apc_thread_id_ = 0U;
  apc_routine_ = 0U;
  apc_context_ = 0U;
  fire_count_ = 0U;
  return true;
}

bool XTimer::SetTimer(std::int64_t due_time_100ns, std::uint32_t period_ms,
                      std::uint32_t dpc_routine, std::uint32_t dpc_context, std::uint32_t dpc_arg1,
                      std::uint32_t dpc_arg2, std::uint32_t dpc_arg3) {
  const auto due_tp = ComputeNtDueTime(due_time_100ns);

  bool was_armed = false;
  ObjectRef<XTimer> prev_wheel_ref;
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    was_armed = armed_;
    signaled_ = false;
    (void)fast_state_.fetch_and(~k_fast_signaled_bit, std::memory_order_acq_rel);
    SyncGuestSignalState(0);
    armed_ = true;
    due_time_ = due_tp;
    ++schedule_token_;
    const std::uint64_t token = schedule_token_;
    period_ms_ = period_ms;
    dpc_routine_ = dpc_routine;
    dpc_context_ = dpc_context;
    dpc_arg1_ = dpc_arg1;
    dpc_arg2_ = dpc_arg2;
    dpc_arg3_ = dpc_arg3;
    apc_thread_id_ = 0U;
    apc_routine_ = 0U;
    apc_context_ = 0U;
    // Schedule atomically under WaitCoordinator::mutex() so Cancel() / re-SetTimer() cannot race
    // and leave stale ObjectRef<XTimer> entries in TimerWheel.
    if (TimerWheel* wheel = ResolveTimerWheel(); wheel != nullptr) {
      prev_wheel_ref = wheel->ScheduleReplacing(this, due_tp, token);
    }
  }
  prev_wheel_ref.Reset();
  return was_armed;
}

bool XTimer::SetTimerApc(std::int64_t due_time_100ns, std::uint32_t period_ms,
                         std::uint32_t apc_thread_id, std::uint32_t apc_routine,
                         std::uint32_t apc_context) {
  const auto due_tp = ComputeNtDueTime(due_time_100ns);

  bool was_armed = false;
  ObjectRef<XTimer> prev_wheel_ref;
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    was_armed = armed_;
    signaled_ = false;
    (void)fast_state_.fetch_and(~k_fast_signaled_bit, std::memory_order_acq_rel);
    SyncGuestSignalState(0);
    armed_ = true;
    due_time_ = due_tp;
    ++schedule_token_;
    const std::uint64_t token = schedule_token_;
    period_ms_ = period_ms;
    dpc_routine_ = 0U;
    dpc_context_ = 0U;
    dpc_arg1_ = 0U;
    dpc_arg2_ = 0U;
    dpc_arg3_ = 0U;
    apc_thread_id_ = apc_thread_id;
    apc_routine_ = apc_routine & ~1U;
    apc_context_ = apc_context;
    if (TimerWheel* wheel = ResolveTimerWheel(); wheel != nullptr) {
      prev_wheel_ref = wheel->ScheduleReplacing(this, due_tp, token);
    }
  }
  prev_wheel_ref.Reset();
  return was_armed;
}

void XTimer::SetHostCallback(std::function<void()> callback) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  host_callback_ = std::move(callback);
}

bool XTimer::Cancel() {
  bool was_armed = false;
  ObjectRef<XTimer> wheel_ref;
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    was_armed = armed_;
    armed_ = false;
    due_time_ = {};
    ++schedule_token_;
    period_ms_ = 0U;
    apc_thread_id_ = 0U;
    apc_routine_ = 0U;
    apc_context_ = 0U;
    SyncGuestSignalState(signaled_ ? 1 : 0);
    if (TimerWheel* wheel = ResolveTimerWheel(); wheel != nullptr) {
      wheel_ref = wheel->CancelAndDetach(this);
    }
  }
  wheel_ref.Reset();
  return was_armed;
}

bool XTimer::is_armed() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return armed_;
}

std::uint32_t XTimer::period_ms() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return period_ms_;
}

std::uint64_t XTimer::fire_count() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return fire_count_;
}

std::int64_t XTimer::QueryRemainingTime100ns() const noexcept {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  if (!armed_) {
    return 0LL;
  }
  const auto now = std::chrono::steady_clock::now();
  if (due_time_ <= now) {
    return 0LL;
  }
  const auto remaining_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(due_time_ - now).count();
  return std::max<std::int64_t>(1LL, remaining_ns / 100LL);
}

void XTimer::OnTimerFired(std::uint64_t token,
                          std::chrono::steady_clock::time_point fired_due_time) {
  std::uint32_t dpc_routine = 0U;
  std::uint32_t dpc_context = 0U;
  std::uint32_t dpc_arg1 = 0U;
  std::uint32_t dpc_arg2 = 0U;
  std::uint32_t dpc_arg3 = 0U;
  std::uint32_t apc_thread_id = 0U;
  std::uint32_t apc_routine = 0U;
  std::uint32_t apc_context = 0U;
  std::uint32_t period = 0U;
  std::function<void()> host_cb;
  TimerWheel* wheel = nullptr;

  {
    WaitCoordinator& coord = wait_coordinator();
    WaitCoordinator::WakeBatch wake_batch;
    {
      std::scoped_lock lock(coord.mutex());
      if (!armed_ || token != schedule_token_) {
        return;
      }

      signaled_ = true;
      (void)fast_state_.fetch_or(k_fast_signaled_bit, std::memory_order_acq_rel);
      SyncGuestSignalState(1);
      ++fire_count_;
      dpc_routine = dpc_routine_;
      dpc_context = dpc_context_;
      dpc_arg1 = dpc_arg1_;
      dpc_arg2 = dpc_arg2_;
      dpc_arg3 = dpc_arg3_;
      apc_thread_id = apc_thread_id_;
      apc_routine = apc_routine_;
      apc_context = apc_context_;
      period = period_ms_;
      host_cb = host_callback_;
      wheel = ResolveTimerWheel();

      if (period == 0U) {
        armed_ = false;
        due_time_ = {};
      } else {
        const auto now = std::chrono::steady_clock::now();
        auto tentative_next = fired_due_time + std::chrono::milliseconds(period);
        if (tentative_next < now) {
          tentative_next = now + std::chrono::milliseconds(period);
        }
        due_time_ = tentative_next;
      }
      if (HasWaitersLocked()) {
        const std::uint32_t max_wake = (timer_type_ == TimerType::kNotificationTimer)
                                           ? std::numeric_limits<std::uint32_t>::max()
                                           : 1U;
        (void)coord.WakeObjectLocked(this, max_wake, &wake_batch);
      }
    }
  }

  if (apc_routine != 0U && apc_thread_id != 0U && kernel_state_ != nullptr) {
    if (ObjectRef<XThread> target = kernel_state_->GetThreadById(apc_thread_id);
        target && !target->is_terminated()) {
      const std::uint64_t now_ft = base::QueryGuestSystemTime();
      const auto time_low = static_cast<std::uint32_t>(now_ft & 0xFFFFFFFFULL);
      const auto time_high = static_cast<std::uint32_t>(now_ft >> 32U);
      target->EnqueueApc(apc_routine, apc_context, time_low, time_high);
    }
  } else if (dpc_routine != 0U && kernel_state_ != nullptr) {
    kernel_state_->QueueDpc(dpc_routine, dpc_context, dpc_arg1, dpc_arg2, dpc_arg3);
  }
  if (host_cb) {
    host_cb();
  }

  if (period > 0U && wheel != nullptr) {
    const auto now = std::chrono::steady_clock::now();
    auto next_due = fired_due_time + std::chrono::milliseconds(period);
    if (next_due < now) {
      next_due = now + std::chrono::milliseconds(period);
    }

    ObjectRef<XTimer> prev_wheel_ref;
    {
      WaitCoordinator& coord = wait_coordinator();
      std::scoped_lock lock(coord.mutex());
      if (armed_ && (token == schedule_token_)) {
        due_time_ = next_due;
        prev_wheel_ref = wheel->ScheduleReplacing(this, next_due, token);
      }
    }
    prev_wheel_ref.Reset();
  }
}

void XTimer::OnAllHandlesClosed() {
  (void)Cancel();
}

bool XTimer::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                              std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
  if ((cur & k_fast_init_bit) != 0ULL) {
    return (cur & k_fast_signaled_bit) != 0ULL;
  }
  return signaled_;
}

WaitAcquireResult XTimer::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                           bool /*entered_wait*/,
                                           std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  const bool is_sig =
      ((fast_state_.load(std::memory_order_acquire) & k_fast_init_bit) != 0ULL)
          ? ((fast_state_.load(std::memory_order_acquire) & k_fast_signaled_bit) != 0ULL)
          : signaled_;
  if (!is_sig) {
    return WaitAcquireResult::kNotSignaled;
  }
  if (timer_type_ == TimerType::kSynchronizationTimer) {
    (void)fast_state_.fetch_and(~k_fast_signaled_bit, std::memory_order_acq_rel);
    signaled_ = false;
    SyncGuestSignalState(0);
  }
  return WaitAcquireResult::kAcquired;
}

}  // namespace xello::kernel
