// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"

#include <cstdint>

namespace xello::kernel {

// Xbox 360 / NT KSEMAPHORE waitable counting semaphore.
class XSemaphore final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kSemaphore;

  explicit XSemaphore(KernelState* kernel_state) noexcept;
  ~XSemaphore() override = default;

  [[nodiscard]] bool Initialize(std::int32_t initial_count, std::int32_t maximum_count);

  using XObject::Release;

  // Increments the semaphore count by `release_count` (must be > 0 and not exceed maximum_count).
  // Returns x_status_success, x_status_invalid_parameter, or x_status_semaphore_limit_exceeded.
  [[nodiscard]] std::uint32_t Release(std::int32_t release_count,
                                      std::int32_t* out_previous_count = nullptr);
  [[nodiscard]] std::uint32_t ReleaseSemaphore(std::int32_t release_count,
                                               std::int32_t* out_previous_count = nullptr) {
    return Release(release_count, out_previous_count);
  }

  [[nodiscard]] std::int32_t current_count() const noexcept;
  [[nodiscard]] std::int32_t maximum_count() const noexcept { return maximum_count_; }

 protected:
  [[nodiscard]] std::uint32_t SignalForWaitLocked() noexcept override;
  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;

 private:
  std::int32_t count_ = 0;
  std::int32_t maximum_count_ = 0;
};

}  // namespace xello::kernel
