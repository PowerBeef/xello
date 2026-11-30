// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/kernel/xtimer.h"

#include "xmetal/base/clock.h"
#include "xmetal/base/threading.h"
#include "xmetal/kernel/kernel_state.h"

#include <algorithm>
#include <utility>

namespace xmetal::kernel {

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
  worker_ = base::SpawnThread(base::ThreadRole::kGuestCpu, "xmetal-timer-wheel",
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
  if (timer == nullptr) {
    return;
  }
  {
    std::scoped_lock lock(mutex_);
    if (!running_ || stop_requested_) {
      return;
    }
    std::erase_if(entries_,
                  [timer](const ScheduledEntry& entry) { return entry.timer.Get() == timer; });
    entries_.push_back(ScheduledEntry{
        .due_time = due_time,
        .timer = RetainObject(timer),
        .token = token,
    });
  }
  cv_.notify_all();
}

void TimerWheel::Cancel(const XTimer* timer) {
  if (timer == nullptr) {
    return;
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
  removed.Reset();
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
  armed_ = false;
  period_ms_ = 0U;
  dpc_routine_ = 0U;
  dpc_context_ = 0U;
  dpc_arg1_ = 0U;
  dpc_arg2_ = 0U;
  fire_count_ = 0U;
  return true;
}

bool XTimer::SetTimer(std::int64_t due_time_100ns, std::uint32_t period_ms,
                      std::uint32_t dpc_routine, std::uint32_t dpc_context, std::uint32_t dpc_arg1,
                      std::uint32_t dpc_arg2) {
  std::chrono::nanoseconds delay_ns{0};
  if (due_time_100ns < 0) {
    const auto rel_100ns = static_cast<std::uint64_t>(-due_time_100ns);
    delay_ns = std::chrono::nanoseconds(rel_100ns * 100ULL);
  } else if (due_time_100ns > 0) {
    const std::uint64_t now_filetime = base::QueryGuestSystemTime();
    const auto target_filetime = static_cast<std::uint64_t>(due_time_100ns);
    if (target_filetime > now_filetime) {
      delay_ns = std::chrono::nanoseconds((target_filetime - now_filetime) * 100ULL);
    }
  }

  const auto due_tp = std::chrono::steady_clock::now() + delay_ns;

  bool was_armed = false;
  std::uint64_t token = 0U;
  TimerWheel* wheel = nullptr;
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    was_armed = armed_;
    signaled_ = false;
    armed_ = true;
    ++schedule_token_;
    token = schedule_token_;
    period_ms_ = period_ms;
    dpc_routine_ = dpc_routine;
    dpc_context_ = dpc_context;
    dpc_arg1_ = dpc_arg1;
    dpc_arg2_ = dpc_arg2;
    wheel = ResolveTimerWheel();
  }

  if (wheel != nullptr) {
    wheel->Schedule(this, due_tp, token);
  }
  return was_armed;
}

void XTimer::SetHostCallback(std::function<void()> callback) {
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  host_callback_ = std::move(callback);
}

bool XTimer::Cancel() {
  bool was_armed = false;
  TimerWheel* wheel = nullptr;
  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    was_armed = armed_;
    armed_ = false;
    ++schedule_token_;
    period_ms_ = 0U;
    wheel = ResolveTimerWheel();
  }

  if (wheel != nullptr) {
    wheel->Cancel(this);
  }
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

void XTimer::OnTimerFired(std::uint64_t token,
                          std::chrono::steady_clock::time_point fired_due_time) {
  std::uint32_t dpc_routine = 0U;
  std::uint32_t dpc_context = 0U;
  std::uint32_t dpc_arg1 = 0U;
  std::uint32_t dpc_arg2 = 0U;
  std::uint32_t period = 0U;
  std::function<void()> host_cb;
  TimerWheel* wheel = nullptr;

  {
    WaitCoordinator& coord = wait_coordinator();
    std::scoped_lock lock(coord.mutex());
    if (!armed_ || token != schedule_token_) {
      return;
    }

    signaled_ = true;
    ++fire_count_;
    dpc_routine = dpc_routine_;
    dpc_context = dpc_context_;
    dpc_arg1 = dpc_arg1_;
    dpc_arg2 = dpc_arg2_;
    period = period_ms_;
    host_cb = host_callback_;
    wheel = ResolveTimerWheel();

    if (period == 0U) {
      armed_ = false;
    }
    coord.NotifyAllLocked();
  }

  if (dpc_routine != 0U && kernel_state_ != nullptr) {
    kernel_state_->QueueDpc(dpc_routine, dpc_context, dpc_arg1, dpc_arg2);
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

    bool still_valid = false;
    {
      WaitCoordinator& coord = wait_coordinator();
      std::scoped_lock lock(coord.mutex());
      still_valid = armed_ && (token == schedule_token_);
    }
    if (still_valid) {
      wheel->Schedule(this, next_due, token);
    }
  }
}

void XTimer::OnAllHandlesClosed() {
  (void)Cancel();
}

bool XTimer::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                              std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return signaled_;
}

WaitAcquireResult XTimer::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                           bool /*entered_wait*/,
                                           std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  if (!signaled_) {
    return WaitAcquireResult::kNotSignaled;
  }
  if (timer_type_ == TimerType::kSynchronizationTimer) {
    signaled_ = false;
  }
  return WaitAcquireResult::kAcquired;
}

}  // namespace xmetal::kernel
