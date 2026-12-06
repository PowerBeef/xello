// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/xinput_state.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string_view>

namespace xello::hid {

// Pure C++23 input subsystem interface (zero GameController/CoreHaptics/Obj-C headers exposed).
class IInputSystem {
 public:
  IInputSystem() = default;
  virtual ~IInputSystem() = default;
  IInputSystem(const IInputSystem&) = delete;
  IInputSystem& operator=(const IInputSystem&) = delete;
  IInputSystem(IInputSystem&&) = delete;
  IInputSystem& operator=(IInputSystem&&) = delete;

  virtual bool Initialize() { return true; }
  virtual void Shutdown() {}

  virtual InputResult GetState(std::uint32_t user_index, XInputState* out_state) = 0;
  // Pre-deadzone 1:1 raw controller state for Xbox 360 XamInputRawState (defaults to GetState).
  virtual InputResult GetRawState(std::uint32_t user_index, XInputState* out_state) {
    return GetState(user_index, out_state);
  }
  virtual InputResult SetState(std::uint32_t user_index, const XInputVibration& vibration) = 0;
  virtual InputResult GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                                      XInputCapabilities* out_caps) = 0;
  virtual InputResult GetKeystroke(std::uint32_t user_index, std::uint32_t flags,
                                   XInputKeystroke* out_keystroke) = 0;
  virtual void SetVirtualState(std::uint32_t user_index, const XInputGamepad& gamepad) = 0;

  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
  [[nodiscard]] std::string_view backend_name() const noexcept { return BackendName(); }
};

// Headless & deterministic-testing input backend.
// Reports user 0 connected by default (configurable) with zeroed/injectable gamepad state.
class NullInputSystem final : public IInputSystem {
 public:
  NullInputSystem() noexcept;
  ~NullInputSystem() override = default;

  bool Initialize() override;
  void Shutdown() override;

  InputResult GetState(std::uint32_t user_index, XInputState* out_state) override;
  InputResult SetState(std::uint32_t user_index, const XInputVibration& vibration) override;
  InputResult GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                              XInputCapabilities* out_caps) override;
  InputResult GetKeystroke(std::uint32_t user_index, std::uint32_t flags,
                           XInputKeystroke* out_keystroke) override;
  void SetVirtualState(std::uint32_t user_index, const XInputGamepad& gamepad) override;

  [[nodiscard]] std::string_view BackendName() const noexcept override;

  // Test & runtime inspection controls.
  void SetUserConnected(std::uint32_t user_index, bool connected);
  [[nodiscard]] bool IsUserConnected(std::uint32_t user_index) const noexcept;
  [[nodiscard]] XInputVibration GetLastVibration(std::uint32_t user_index) const noexcept;
  void PushVirtualKeystroke(const XInputKeystroke& keystroke);
  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }

 private:
  struct UserSlot {
    bool connected = false;
    XInputState state{};
    XInputVibration last_vibration{};
  };

  std::atomic<bool> initialized_{false};
  mutable std::mutex mutex_;
  std::array<UserSlot, max_input_users> users_{};
  std::deque<XInputKeystroke> keystroke_queue_;
};

std::string_view ModuleName() noexcept;

}  // namespace xello::hid
