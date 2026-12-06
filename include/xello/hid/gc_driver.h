// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/xinput_state.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace xello::hid {

// macOS 27 GCControllerHomeButtonSettingsManager in-app Guide/Home button policy.
enum class GuideButtonAction : std::uint8_t {
  kUnknown = 0U,        // Unavailable (e.g., no controller connected or permission error).
  kSystemDefault = 1U,  // macOS handles Guide press with system default action.
  kDeferToApp =
      2U,  // macOS defers Guide press to Xello when preferredSystemGestureState is Disabled.
  kDisabled = 3U,  // System Home button response is disabled; Xello receives press directly.
};

[[nodiscard]] constexpr std::string_view GuideButtonActionName(GuideButtonAction action) noexcept {
  switch (action) {
    case GuideButtonAction::kUnknown:
      return "unknown";
    case GuideButtonAction::kSystemDefault:
      return "system_default";
    case GuideButtonAction::kDeferToApp:
      return "defer_to_app";
    case GuideButtonAction::kDisabled:
      return "disabled";
  }
  return "unknown";
}

// Battery state reported by GCDeviceBattery.
enum class BatteryState : std::uint8_t {
  kUnknown = 0U,
  kDischarging = 1U,
  kCharging = 2U,
  kFull = 3U,
};

// Sony DualSense adaptive trigger resistance profile (GCDualSenseAdaptiveTrigger).
enum class AdaptiveTriggerMode : std::uint8_t {
  kOff = 0U,
  kFeedback = 1U,
  kWeapon = 2U,
  kVibration = 3U,
  kSlopeFeedback = 4U,
};

struct AdaptiveTriggerConfig {
  AdaptiveTriggerMode mode = AdaptiveTriggerMode::kOff;
  float start_position = 0.0f;  // [0.0, 1.0]
  float end_position = 1.0f;    // [0.0, 1.0], must exceed start_position for Weapon/SlopeFeedback
  float start_strength = 0.0f;  // [0.0, 1.0] (also resistiveStrength / amplitude)
  float end_strength = 0.0f;    // [0.0, 1.0] (SlopeFeedback only)
  float frequency = 0.0f;       // [0.0, 1.0] (Vibration only)

  [[nodiscard]] constexpr bool operator==(const AdaptiveTriggerConfig&) const noexcept = default;
};

// Pure C++23 controller metadata snapshot suitable for Swift UI (XelloBridge) display.
struct ConnectedControllerInfo {
  std::uint32_t user_index = 0U;
  bool connected = false;
  ControllerKind kind = ControllerKind::kUnknown;
  std::string vendor_name;
  std::string product_category;
  bool has_haptics = false;
  bool has_dual_handle_haptics = false;
  bool has_impulse_triggers = false;
  bool has_adaptive_triggers = false;
  bool has_home_button = false;
  bool has_elite_paddles = false;
  float battery_level = -1.0f;  // [0.0, 1.0] when available, -1.0 when unknown.
  BatteryState battery_state = BatteryState::kUnknown;
};

// Detailed result from macOS 27 GCControllerHomeButtonSettingsManager query.
struct GuideButtonSettingsResult {
  GuideButtonAction action = GuideButtonAction::kUnknown;
  bool user_customized = false;
  std::string error_message;
};

struct GCDriverConfig {
  bool monitor_background_events = false;
  bool enable_haptics = true;
  bool enable_guide_button_capture = true;
  GamepadMappingConfig mapping{};
  RumbleMappingConfig rumble{};
};

using GuideButtonCallback = std::function<void(std::uint32_t user_index, bool pressed)>;
using GuideSettingsChangedCallback = std::function<void(GuideButtonAction new_action)>;
using ControllerConnectionCallback = std::function<void(std::uint32_t user_index, bool connected,
                                                        const ConnectedControllerInfo& info)>;
using GamepadKeystrokeCallback = std::function<void(const XInputKeystroke& keystroke)>;

// Native macOS 27 GameController + GCDeviceHaptics + GCControllerHomeButtonSettingsManager driver.
// Pure C++23 PIMPL header: zero Objective-C, GameController, or CoreHaptics headers leak out.
//
// Hardware note:
//   Supports up to 4 simultaneous players across Bluetooth/USB Xbox Wireless Controllers
//   (Xbox One S, Series X|S, Elite Series 2 paddles), Sony DualSense / DualShock 4,
//   Nintendo Switch Pro, and MFi controllers.
//   Legacy wired USB Xbox 360 controllers use Microsoft's proprietary XUSB protocol and are NOT
//   enumerated by Apple's GameController framework; those belong to an optional out-of-scope
//   IOKit backend behind IInputSystem.
class GCInputDriver {
 public:
  struct Impl;

  explicit GCInputDriver(GCDriverConfig config = {});
  ~GCInputDriver();

  GCInputDriver(const GCInputDriver&) = delete;
  GCInputDriver& operator=(const GCInputDriver&) = delete;
  GCInputDriver(GCInputDriver&&) = delete;
  GCInputDriver& operator=(GCInputDriver&&) = delete;

  bool Initialize();
  void Shutdown();
  [[nodiscard]] bool IsInitialized() const noexcept;

  // Lock-free, zero-Obj-C synchronous snapshot read for guest XamInputGetState (< 4 ms target).
  [[nodiscard]] InputResult GetState(
      std::uint32_t user_index, XInputState* out_state,
      std::uint64_t* out_sample_timestamp_ns = nullptr) const noexcept;
  // Lock-free pre-deadzone raw snapshot read for guest XamInputRawState.
  [[nodiscard]] InputResult GetRawState(
      std::uint32_t user_index, XInputState* out_state,
      std::uint64_t* out_sample_timestamp_ns = nullptr) const noexcept;

  [[nodiscard]] bool IsControllerConnected(std::uint32_t user_index) const noexcept;
  [[nodiscard]] std::uint32_t ConnectedCount() const noexcept;
  [[nodiscard]] ConnectedControllerInfo GetControllerInfo(std::uint32_t user_index) const;
  [[nodiscard]] std::array<ConnectedControllerInfo, max_input_users> GetAllControllerInfo() const;

  // Dual-motor XInput rumble via continuous CHHapticDynamicParameter modulation.
  InputResult SetVibration(std::uint32_t user_index, const XInputVibration& vibration);
  // Optional Xbox Impulse Trigger haptics (GCHapticsLocalityLeftTrigger / RightTrigger).
  InputResult SetImpulseTriggerVibration(std::uint32_t user_index, float left_intensity,
                                         float right_intensity);
  // Optional Sony DualSense resistive trigger configuration (GCDualSenseAdaptiveTrigger).
  InputResult SetDualSenseAdaptiveTrigger(std::uint32_t user_index, bool right_trigger,
                                          const AdaptiveTriggerConfig& config);

  [[nodiscard]] XInputVibration GetLastVibration(std::uint32_t user_index) const noexcept;
  void SetRumbleEnabled(bool enabled) noexcept;
  [[nodiscard]] bool IsRumbleEnabled() const noexcept;

  InputResult GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                              XInputCapabilities* out_caps) const;
  [[nodiscard]] bool PollRepeatKeystroke(std::uint32_t user_index, std::uint64_t now_ns,
                                         XInputKeystroke* out_keystroke);

  // macOS 27 Xbox Guide / Home button settings integration.
  [[nodiscard]] GuideButtonAction QueryGuideButtonSetting() const;
  [[nodiscard]] GuideButtonSettingsResult QueryGuideButtonSettingDetailed() const;
  bool OpenGuideButtonSettings(std::string* out_error = nullptr) const;

  void SetGuideButtonCallback(GuideButtonCallback callback);
  void SetGuideSettingsChangedCallback(GuideSettingsChangedCallback callback);
  void SetConnectionCallback(ControllerConnectionCallback callback);
  void SetKeystrokeCallback(GamepadKeystrokeCallback callback);

  void SetMappingConfig(const GamepadMappingConfig& config);
  [[nodiscard]] GamepadMappingConfig GetMappingConfig() const;
  void SetRumbleConfig(const RumbleMappingConfig& config);
  [[nodiscard]] RumbleMappingConfig GetRumbleConfig() const;
  void SetKeystrokeRepeatConfig(const KeystrokeRepeatConfig& config);
  [[nodiscard]] KeystrokeRepeatConfig GetKeystrokeRepeatConfig() const;

  // Pure helpers mapping macOS 27 Home action values, battery states, adaptive trigger bounds,
  // and controller classification metadata.
  [[nodiscard]] static GuideButtonAction MapRawInAppHomeAction(std::int64_t raw_action) noexcept;
  [[nodiscard]] static BatteryState MapRawBatteryState(std::int64_t raw_battery_state) noexcept;
  [[nodiscard]] static AdaptiveTriggerConfig SanitizeAdaptiveTriggerConfig(
      const AdaptiveTriggerConfig& config) noexcept;
  [[nodiscard]] static ControllerKind ClassifyControllerMetadata(
      bool is_xbox_profile, bool is_dualsense_profile, bool is_dualshock_profile,
      bool has_extended_gamepad, std::string_view product_category,
      std::string_view vendor_name) noexcept;

  // Deterministic test helpers backed by Apple's GCController +controllerWithExtendedGamepad
  // and CoreHaptics CHHapticPattern / CHHapticDynamicParameter construction.
  // Allows end-to-end testing of GameController attach/read/capabilities/haptics/detach headless.
  struct SyntheticHapticsMetrics {
    std::uint32_t engine_starts = 0U;
    std::uint32_t player_starts = 0U;
    std::uint32_t player_rebuilds = 0U;
    std::uint32_t dynamic_updates = 0U;
    std::uint64_t coalesced_updates = 0U;
    std::uint64_t scheduled_dispatches = 0U;
    float last_left_intensity = 0.0f;
    float last_right_intensity = 0.0f;
    float last_left_trigger_intensity = 0.0f;
    float last_right_trigger_intensity = 0.0f;
  };

  std::int32_t AttachSyntheticSnapshotControllerForTesting();
  bool UpdateSyntheticSnapshotForTesting(std::uint32_t user_index, const RawGamepadSample& sample);
  bool DetachSyntheticSnapshotControllerForTesting(std::uint32_t user_index);
  void TriggerGuideButtonForTesting(std::uint32_t user_index, bool pressed);
  bool DispatchGuideButtonOnHandlerQueueForTesting(std::uint32_t user_index, bool pressed);
  bool ExerciseNotificationLifecycleForTesting();
  bool AttachSyntheticHapticsForTesting(std::uint32_t user_index, bool dual_handle,
                                        bool impulse_triggers);
  bool TriggerSyntheticHapticsResetForTesting(std::uint32_t user_index, bool permanent_stop);
  bool FailNextSyntheticStartPlayerForTesting(std::uint32_t user_index);
  [[nodiscard]] SyntheticHapticsMetrics QuerySyntheticHapticsMetricsForTesting(
      std::uint32_t user_index) const;
  [[nodiscard]] static bool ValidateCoreHapticsPatternForTesting(float base_sharpness,
                                                                 float dynamic_intensity,
                                                                 float dynamic_sharpness);

 private:
  std::shared_ptr<Impl> impl_;
};

}  // namespace xello::hid
