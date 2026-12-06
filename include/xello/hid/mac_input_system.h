// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/gc_driver.h"
#include "xello/hid/input_system.h"
#include "xello/hid/keyboard_driver.h"
#include "xello/hid/xinput_state.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace xello::hid {

// Lock-free synchronous poll latency telemetry reported for Instruments / Swift HUD diagnostics.
struct InputLatencyStats {
  std::uint64_t total_polls = 0U;
  std::uint64_t total_poll_duration_ns = 0U;
  std::uint64_t last_poll_duration_ns = 0U;
  std::uint64_t max_poll_duration_ns = 0U;
  std::uint64_t last_event_to_poll_latency_ns = 0U;

  [[nodiscard]] constexpr double avg_poll_duration_us() const noexcept {
    if (total_polls == 0U) {
      return 0.0;
    }
    return static_cast<double>(total_poll_duration_ns) /
           (static_cast<double>(total_polls) * 1000.0);
  }

  [[nodiscard]] constexpr double max_poll_duration_us() const noexcept {
    return static_cast<double>(max_poll_duration_ns) / 1000.0;
  }
};

struct MacInputConfig {
  bool apply_cvar_overrides = true;
  bool keyboard_enabled = true;
  GCDriverConfig gc_config{};
  KeyboardDriverConfig keyboard_config{};
};

// Composite macOS 27 IInputSystem combining native GameController (slots 0..3) with automatic
// KeyboardDriver fallback on slot 0 whenever no physical controller occupies slot 0 (controlled
// by MacInputConfig::keyboard_enabled and the hid.keyboard_enabled CVar).
//
// Pure C++23 PIMPL header: zero Objective-C, GameController, CoreHaptics, or AppKit headers leak.
class MacInputSystem final : public IInputSystem {
 public:
  struct Impl;

  explicit MacInputSystem(MacInputConfig config = {});
  ~MacInputSystem() override;

  MacInputSystem(const MacInputSystem&) = delete;
  MacInputSystem& operator=(const MacInputSystem&) = delete;
  MacInputSystem(MacInputSystem&&) = delete;
  MacInputSystem& operator=(MacInputSystem&&) = delete;

  // IInputSystem implementation.
  bool Initialize() override;
  void Shutdown() override;

  InputResult GetState(std::uint32_t user_index, XInputState* out_state) override;
  InputResult GetRawState(std::uint32_t user_index, XInputState* out_state) override;
  InputResult SetState(std::uint32_t user_index, const XInputVibration& vibration) override;
  InputResult GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                              XInputCapabilities* out_caps) override;
  InputResult GetKeystroke(std::uint32_t user_index, std::uint32_t flags,
                           XInputKeystroke* out_keystroke) override;
  void SetVirtualState(std::uint32_t user_index, const XInputGamepad& gamepad) override;

  [[nodiscard]] std::string_view BackendName() const noexcept override;

  // Lifecycle & connectivity inspection (for Swift UI / XelloBridge).
  [[nodiscard]] bool IsInitialized() const noexcept;
  [[nodiscard]] bool IsUserConnected(std::uint32_t user_index) const noexcept;
  [[nodiscard]] std::uint32_t ConnectedUserCount() const noexcept;
  [[nodiscard]] ConnectedControllerInfo GetControllerInfo(std::uint32_t user_index) const;
  [[nodiscard]] std::array<ConnectedControllerInfo, max_input_users> GetAllControllerInfo() const;

  // Keyboard fallback & AppKit / GCKeyboard event routing.
  void SetKeyboardFallbackEnabled(bool enabled) noexcept;
  [[nodiscard]] bool IsKeyboardFallbackEnabled() const noexcept;
  bool SetKeyState(std::uint16_t mac_key_code, bool pressed);
  bool HandleAppKitKeyEvent(const void* ns_event);
  bool HandleGCKeyCode(std::int64_t gc_key_code, bool pressed);
  void ResetKeyboardState();

  // Haptics, Impulse Triggers & DualSense Adaptive Triggers.
  void SetRumbleEnabled(bool enabled) noexcept;
  [[nodiscard]] bool IsRumbleEnabled() const noexcept;
  [[nodiscard]] XInputVibration GetLastVibration(std::uint32_t user_index) const noexcept;
  InputResult SetImpulseTriggerVibration(std::uint32_t user_index, float left_intensity,
                                         float right_intensity);
  InputResult SetDualSenseAdaptiveTrigger(std::uint32_t user_index, bool right_trigger,
                                          const AdaptiveTriggerConfig& config);

  // macOS 27 Xbox Guide / Home button management.
  [[nodiscard]] GuideButtonAction QueryGuideButtonSetting() const;
  [[nodiscard]] GuideButtonSettingsResult QueryGuideButtonSettingDetailed() const;
  bool OpenGuideButtonSettings(std::string* out_error = nullptr) const;
  void SetGuideButtonCallback(GuideButtonCallback callback);
  void SetGuideSettingsChangedCallback(GuideSettingsChangedCallback callback);
  void SetConnectionCallback(ControllerConnectionCallback callback);

  // Keystroke injection, auto-repeat timing & virtual-state test controls.
  void PushKeystroke(const XInputKeystroke& keystroke);
  void SetKeystrokeRepeatConfig(const KeystrokeRepeatConfig& config) noexcept;
  [[nodiscard]] KeystrokeRepeatConfig GetKeystrokeRepeatConfig() const noexcept;
  void ClearVirtualState(std::uint32_t user_index);

  // Synchronous poll latency telemetry.
  [[nodiscard]] InputLatencyStats GetLatencyStats() const noexcept;
  void ResetLatencyStats() noexcept;

  // Direct sub-driver accessors for advanced configuration & testing.
  [[nodiscard]] GCInputDriver& gc_driver() noexcept;
  [[nodiscard]] const GCInputDriver& gc_driver() const noexcept;
  [[nodiscard]] KeyboardDriver& keyboard_driver() noexcept;
  [[nodiscard]] const KeyboardDriver& keyboard_driver() const noexcept;

 private:
  std::shared_ptr<Impl> impl_;
};

}  // namespace xello::hid
