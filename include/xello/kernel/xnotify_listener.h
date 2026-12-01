// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>

namespace xello::kernel {

// Xbox 360 XAM notification area bitmasks (area index encoded in notification_id[31:25]).
inline constexpr std::uint64_t x_notify_area_system = 0x00000001ULL;
inline constexpr std::uint64_t x_notify_area_live = 0x00000002ULL;
inline constexpr std::uint64_t x_notify_area_friends = 0x00000004ULL;
inline constexpr std::uint64_t x_notify_area_custom = 0x00000008ULL;
inline constexpr std::uint64_t x_notify_area_xmp = 0x00000020ULL;
inline constexpr std::uint64_t x_notify_area_msgr = 0x00000040ULL;
inline constexpr std::uint64_t x_notify_area_party = 0x00000080ULL;
inline constexpr std::uint64_t x_notify_area_all = 0xFFFFFFFFULL;

// Common Xbox 360 notification IDs (clean-room public constants).
inline constexpr std::uint32_t x_notify_sys_ui = 0x00000009U;
inline constexpr std::uint32_t x_notify_sys_signin_changed = 0x0000000AU;
inline constexpr std::uint32_t x_notify_sys_storage_devices_changed = 0x0000000BU;
inline constexpr std::uint32_t x_notify_sys_profile_setting_changed = 0x0000000EU;
inline constexpr std::uint32_t x_notify_sys_input_devices_changed = 0x00000012U;
inline constexpr std::uint32_t x_notify_live_connection_changed = 0x02000001U;

struct XNotification {
  std::uint32_t id = 0U;
  std::uint32_t data = 0U;
};

// Mask-filtered waitable notification queue backing XamNotifyCreateListener / XamNotifyGetNext.
class XNotifyListener final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kNotifyListener;

  explicit XNotifyListener(KernelState* kernel_state) noexcept;
  ~XNotifyListener() override;

  bool Initialize(std::uint64_t mask, std::uint32_t max_version = 0U);

  // Enqueues (id, data) if `MatchesMask(id)` is true and wakes waiters.
  // Returns true if accepted by the listener's mask.
  bool EnqueueNotification(std::uint32_t id, std::uint32_t data);

  // Dequeues the oldest pending notification. Returns false if the queue is empty.
  bool DequeueNotification(std::uint32_t* out_id, std::uint32_t* out_data);

  // Dequeues the oldest pending notification matching `id`. Returns false if none present.
  bool DequeueNotificationById(std::uint32_t id, std::uint32_t* out_data);

  // Returns true iff at least one notification is queued (also drives Wait/WaitMultiple).
  [[nodiscard]] bool IsSignaled() const noexcept;
  [[nodiscard]] std::size_t PendingCount() const noexcept;

  [[nodiscard]] std::uint64_t mask() const noexcept { return mask_; }
  [[nodiscard]] std::uint32_t max_version() const noexcept { return max_version_; }

  [[nodiscard]] static constexpr std::uint64_t AreaBitForNotification(std::uint32_t id) noexcept {
    const std::uint32_t area_index = (id >> 25U) & 0x3FU;
    return 1ULL << area_index;
  }

  [[nodiscard]] bool MatchesMask(std::uint32_t id) const noexcept {
    return (mask_ & AreaBitForNotification(id)) != 0ULL;
  }

 protected:
  void OnAllHandlesClosed() override;

  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;

 private:
  void UnregisterFromKernel();

  std::uint64_t mask_ = 0ULL;
  std::uint32_t max_version_ = 0U;
  std::atomic<bool> registered_{false};
  // Guarded by wait_coordinator().mutex().
  std::deque<XNotification> notifications_;
};

}  // namespace xello::kernel
