// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"

#include <cstdint>

namespace xello::kernel {

// Xbox 360 / NT recursive mutex (KMUTANT) supporting thread ownership tracking, recursive
// acquisition, ReleaseMutant, and abandoned-owner detection when the owning thread terminates.
class XMutant final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kMutant;
  // Sentinel owner ID used when lazily materializing a guest-inline KMUTANT whose signal_state <=
  // 0 without a resolvable guest KTHREAD owner (never collides with guest or host waiter IDs).
  static constexpr std::uint32_t k_unknown_owner_thread_id = 0xEFFFFFFEU;

  explicit XMutant(KernelState* kernel_state) noexcept;
  ~XMutant() override = default;

  bool Initialize(bool initial_owner = false);
  bool InitializeWithOwner(std::uint32_t owner_thread_id, std::uint32_t recursion_count);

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
  [[nodiscard]] std::uint32_t SignalForWaitLocked() noexcept override;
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

}  // namespace xello::kernel
