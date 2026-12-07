// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace xello::kernel {

class XTimer;

// NT TIMER_TYPE numeric values matching Xbox 360 KeInitializeTimerEx / NtCreateTimer.
enum class TimerType : std::uint32_t {
  kNotificationTimer = 0U,     // Manual-reset timer (stays signaled until re-set)
  kSynchronizationTimer = 1U,  // Auto-reset timer (clears on first acquiring waiter)
};

// Cleanly-joinable single-worker timer wheel driving all XTimer expirations and DPC scheduling.
class TimerWheel {
 public:
  TimerWheel() = default;
  ~TimerWheel();

  TimerWheel(const TimerWheel&) = delete;
  TimerWheel& operator=(const TimerWheel&) = delete;
  TimerWheel(TimerWheel&&) = delete;
  TimerWheel& operator=(TimerWheel&&) = delete;

  void Start();
  void Shutdown();

  [[nodiscard]] bool IsRunning() const noexcept;

  void Schedule(XTimer* timer, std::chrono::steady_clock::time_point due_time, std::uint64_t token);
  void Cancel(const XTimer* timer);

  // Lock-safe variants returning any replaced/removed ObjectRef<XTimer> so callers holding
  // WaitCoordinator::mutex() can drop the reference after unlocking.
  [[nodiscard]] ObjectRef<XTimer> ScheduleReplacing(XTimer* timer,
                                                    std::chrono::steady_clock::time_point due_time,
                                                    std::uint64_t token);
  [[nodiscard]] ObjectRef<XTimer> CancelAndDetach(const XTimer* timer);

  [[nodiscard]] std::size_t PendingTimerCount() const noexcept;

 private:
  struct ScheduledEntry {
    std::chrono::steady_clock::time_point due_time;
    ObjectRef<XTimer> timer;
    std::uint64_t token = 0U;
  };

  void WorkerLoop();

  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<ScheduledEntry> entries_;
  std::thread worker_;
  bool running_ = false;
  bool stop_requested_ = false;
};

// Xbox 360 / NT KTIMER supporting one-shot and periodic firing, Wait/WaitMultiple signaling,
// guest DPC callback dispatch (dpc_routine, dpc_context), and optional host callback hooks.
class XTimer final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kTimer;

  explicit XTimer(KernelState* kernel_state) noexcept;
  ~XTimer() override;

  bool Initialize(TimerType timer_type, TimerWheel* timer_wheel = nullptr);

  // Arms the timer (cancelling any previous pending expiration).
  // `due_time_100ns`:
  //   < 0 : relative delay in 100-ns units (e.g. -10'000 = 1 ms from now)
  //   == 0: fire immediately
  //   > 0 : absolute Windows FILETIME (100-ns ticks since 1601-01-01 UTC)
  // `period_ms`: 0 for one-shot; > 0 for periodic re-arming every `period_ms` milliseconds.
  // Returns true if the timer was already armed prior to this call.
  bool SetTimer(std::int64_t due_time_100ns, std::uint32_t period_ms = 0U,
                std::uint32_t dpc_routine = 0U, std::uint32_t dpc_context = 0U,
                std::uint32_t dpc_arg1 = 0U, std::uint32_t dpc_arg2 = 0U,
                std::uint32_t dpc_arg3 = 0U);

  // Arms the timer to queue a user APC on `apc_thread_id` (used by NtSetTimerEx) instead of
  // dispatching on DpcDispatcher.
  bool SetTimerApc(std::int64_t due_time_100ns, std::uint32_t period_ms,
                   std::uint32_t apc_thread_id, std::uint32_t apc_routine,
                   std::uint32_t apc_context);

  // Optional host-side callback invoked each time the timer fires (in addition to any guest DPC).
  void SetHostCallback(std::function<void()> callback);

  // Cancels any pending expiration. Returns true if the timer was armed.
  bool Cancel();

  [[nodiscard]] TimerType timer_type() const noexcept { return timer_type_; }
  [[nodiscard]] bool is_armed() const noexcept;
  [[nodiscard]] std::uint32_t period_ms() const noexcept;
  [[nodiscard]] std::uint64_t fire_count() const noexcept;
  // Returns remaining time until next expiration in 100-ns NT ticks (positive while armed and
  // unexpired; 0 when unarmed, cancelled, or already due).
  [[nodiscard]] std::int64_t QueryRemainingTime100ns() const noexcept;

 protected:
  friend class TimerWheel;

  void OnTimerFired(std::uint64_t token, std::chrono::steady_clock::time_point fired_due_time);
  void OnAllHandlesClosed() override;

  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;

 private:
  TimerWheel* ResolveTimerWheel() const noexcept;

  TimerType timer_type_ = TimerType::kNotificationTimer;
  TimerWheel* timer_wheel_ = nullptr;

  // All mutable runtime fields below are guarded by wait_coordinator().mutex().
  bool signaled_ = false;
  bool armed_ = false;
  std::chrono::steady_clock::time_point due_time_{};
  std::uint64_t schedule_token_ = 0U;
  std::uint32_t period_ms_ = 0U;
  std::uint32_t dpc_routine_ = 0U;
  std::uint32_t dpc_context_ = 0U;
  std::uint32_t dpc_arg1_ = 0U;
  std::uint32_t dpc_arg2_ = 0U;
  std::uint32_t dpc_arg3_ = 0U;
  std::uint32_t apc_thread_id_ = 0U;
  std::uint32_t apc_routine_ = 0U;
  std::uint32_t apc_context_ = 0U;
  std::uint64_t fire_count_ = 0U;
  std::function<void()> host_callback_;
};

}  // namespace xello::kernel
