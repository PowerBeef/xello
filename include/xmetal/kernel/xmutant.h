// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/kernel/xobject.h"

#include <cstdint>

namespace xmetal::kernel {

// Xbox 360 / NT recursive mutex (KMUTANT) supporting thread ownership tracking, recursive
// acquisition, ReleaseMutant, and abandoned-owner detection when the owning thread terminates.
class XMutant final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kMutant;

  explicit XMutant(KernelState* kernel_state) noexcept;
  ~XMutant() override = default;

  bool Initialize(bool initial_owner = false);

  // Releases one level of ownership (or abandons the mutant when `abandon == true`).
  // Returns x_status_success or x_status_mutant_not_owned.
  // When non-null, `*out_previous_count` receives the previous NT signal state
  // (1 - recursion_count before release, i.e., 0 for depth 1, -1 for depth 2, ...).
  [[nodiscard]] std::uint32_t ReleaseMutant(std::uint32_t priority_increment = 0U,
                                            bool abandon = false, bool wait = false,
                                            std::int32_t* out_previous_count = nullptr);

  // Abandons the mutant if currently owned by `thread_id` (invoked on XThread termination).
  void AbandonByThread(std::uint32_t thread_id);

  // Queries NT mutant state (signal count, caller ownership, abandoned flag).
  void QueryState(std::int32_t* out_current_count, bool* out_owned_by_caller,
                  bool* out_abandoned) const noexcept;

  [[nodiscard]] std::uint32_t owner_thread_id() const noexcept;
  [[nodiscard]] std::uint32_t recursion_count() const noexcept;
  [[nodiscard]] bool is_abandoned() const noexcept;

 protected:
  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;

 private:
  // All state guarded by wait_coordinator().mutex().
  std::uint32_t owner_thread_id_ = 0U;
  std::uint32_t recursion_count_ = 0U;
  bool abandoned_ = false;
};

}  // namespace xmetal::kernel
