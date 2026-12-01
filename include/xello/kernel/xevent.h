// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"

#include <cstdint>

namespace xello::kernel {

// NT EVENT_TYPE numeric values matching Xbox 360 KeInitializeEvent / NtCreateEvent.
enum class EventType : std::uint32_t {
  kNotificationEvent = 0U,     // Manual-reset event
  kSynchronizationEvent = 1U,  // Auto-reset event
};

// Xbox 360 / NT KEVENT waitable synchronization primitive.
class XEvent final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kEvent;

  explicit XEvent(KernelState* kernel_state) noexcept;
  ~XEvent() override = default;

  bool Initialize(EventType event_type, bool initial_state);
  bool Initialize(bool manual_reset, bool initial_state) {
    return Initialize(
        manual_reset ? EventType::kNotificationEvent : EventType::kSynchronizationEvent,
        initial_state);
  }

  // Signals the event and wakes waiters. Returns previous state (0 or 1).
  std::int32_t Set();

  // Resets the event to non-signaled. Returns previous state (0 or 1).
  std::int32_t Reset();
  void Clear() { (void)Reset(); }

  // Atomically wakes currently-waiting threads (all for NotificationEvent, one for
  // SynchronizationEvent) and leaves the event non-signaled. Returns previous state (0 or 1).
  std::int32_t Pulse();

  [[nodiscard]] std::int32_t QueryState() const noexcept;
  [[nodiscard]] EventType event_type() const noexcept { return event_type_; }
  [[nodiscard]] bool is_manual_reset() const noexcept {
    return event_type_ == EventType::kNotificationEvent;
  }

 protected:
  [[nodiscard]] std::uint64_t PulseEpochLocked() const noexcept override { return pulse_epoch_; }
  void OnWaitBeginLocked() noexcept override { ++active_waiters_; }
  void OnWaitPulseMissedLocked(std::uint64_t wait_start_pulse_epoch) noexcept override;
  void OnWaitEndLocked() noexcept override;
  [[nodiscard]] std::uint32_t SignalForWaitLocked() noexcept override;
  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;

 private:
  EventType event_type_ = EventType::kNotificationEvent;
  bool signaled_ = false;
  std::uint32_t active_waiters_ = 0U;
  std::uint64_t pulse_epoch_ = 0U;
  std::uint32_t pulse_tickets_ = 0U;
  std::uint32_t pulse_waiters_remaining_ = 0U;
};

}  // namespace xello::kernel
