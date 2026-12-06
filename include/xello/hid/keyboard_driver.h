// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/gc_driver.h"
#include "xello/hid/xinput_state.h"

#include <cstdint>
#include <functional>
#include <memory>

namespace xello::hid {

// Standard macOS ANSI virtual key codes (matching NSEvent.keyCode / HIToolbox Events.h kVK_*).
// Defined here in pure C++23 so callers never need to import AppKit or Carbon headers.
inline constexpr std::uint16_t mac_vk_a = 0x00U;
inline constexpr std::uint16_t mac_vk_s = 0x01U;
inline constexpr std::uint16_t mac_vk_d = 0x02U;
inline constexpr std::uint16_t mac_vk_f = 0x03U;
inline constexpr std::uint16_t mac_vk_z = 0x06U;
inline constexpr std::uint16_t mac_vk_x = 0x07U;
inline constexpr std::uint16_t mac_vk_c = 0x08U;
inline constexpr std::uint16_t mac_vk_v = 0x09U;
inline constexpr std::uint16_t mac_vk_q = 0x0CU;
inline constexpr std::uint16_t mac_vk_w = 0x0DU;
inline constexpr std::uint16_t mac_vk_e = 0x0EU;
inline constexpr std::uint16_t mac_vk_r = 0x0FU;
inline constexpr std::uint16_t mac_vk_1 = 0x12U;
inline constexpr std::uint16_t mac_vk_2 = 0x13U;
inline constexpr std::uint16_t mac_vk_3 = 0x14U;
inline constexpr std::uint16_t mac_vk_4 = 0x15U;
inline constexpr std::uint16_t mac_vk_i = 0x22U;
inline constexpr std::uint16_t mac_vk_return = 0x24U;
inline constexpr std::uint16_t mac_vk_l = 0x25U;
inline constexpr std::uint16_t mac_vk_j = 0x26U;
inline constexpr std::uint16_t mac_vk_k = 0x28U;
inline constexpr std::uint16_t mac_vk_tab = 0x30U;
inline constexpr std::uint16_t mac_vk_space = 0x31U;
inline constexpr std::uint16_t mac_vk_delete = 0x33U;
inline constexpr std::uint16_t mac_vk_escape = 0x35U;
inline constexpr std::uint16_t mac_vk_left_shift = 0x38U;
inline constexpr std::uint16_t mac_vk_left_control = 0x3BU;
inline constexpr std::uint16_t mac_vk_left_arrow = 0x7BU;
inline constexpr std::uint16_t mac_vk_right_arrow = 0x7CU;
inline constexpr std::uint16_t mac_vk_down_arrow = 0x7DU;
inline constexpr std::uint16_t mac_vk_up_arrow = 0x7EU;
inline constexpr std::uint16_t mac_vk_unbound = 0xFFFFU;

// Default keyboard-to-Xbox-360 bindings:
//   - Left Stick:     W / A / S / D (unit-circle normalized on diagonals)
//   - D-Pad:          Arrow Up / Down / Left / Right
//   - Right Stick:    I / J / K / L
//   - Face Buttons:   Space or Z -> A, X -> B, C -> X, V -> Y
//   - Shoulders:      Q -> LB, E -> RB
//   - Triggers:       1 or LeftShift -> LT, 3 or F -> RT
//   - Thumb Clicks:   LeftControl -> L3, R -> R3
//   - System:         Return (Enter) -> Start, Tab or Delete -> Back, Escape -> Xbox Guide
struct KeyboardBindings {
  std::uint16_t left_stick_up = mac_vk_w;
  std::uint16_t left_stick_down = mac_vk_s;
  std::uint16_t left_stick_left = mac_vk_a;
  std::uint16_t left_stick_right = mac_vk_d;

  std::uint16_t right_stick_up = mac_vk_i;
  std::uint16_t right_stick_down = mac_vk_k;
  std::uint16_t right_stick_left = mac_vk_j;
  std::uint16_t right_stick_right = mac_vk_l;

  std::uint16_t dpad_up = mac_vk_up_arrow;
  std::uint16_t dpad_down = mac_vk_down_arrow;
  std::uint16_t dpad_left = mac_vk_left_arrow;
  std::uint16_t dpad_right = mac_vk_right_arrow;

  std::uint16_t button_a = mac_vk_z;
  std::uint16_t button_a_alt = mac_vk_space;
  std::uint16_t button_b = mac_vk_x;
  std::uint16_t button_x = mac_vk_c;
  std::uint16_t button_y = mac_vk_v;

  std::uint16_t left_shoulder = mac_vk_q;
  std::uint16_t right_shoulder = mac_vk_e;
  std::uint16_t left_trigger = mac_vk_1;
  std::uint16_t left_trigger_alt = mac_vk_left_shift;
  std::uint16_t right_trigger = mac_vk_3;
  std::uint16_t right_trigger_alt = mac_vk_f;

  std::uint16_t left_thumb = mac_vk_left_control;
  std::uint16_t right_thumb = mac_vk_r;

  std::uint16_t button_start = mac_vk_return;
  std::uint16_t button_back = mac_vk_tab;
  std::uint16_t button_back_alt = mac_vk_delete;
  std::uint16_t button_guide = mac_vk_escape;

  [[nodiscard]] constexpr bool operator==(const KeyboardBindings&) const noexcept = default;
};

struct KeyboardDriverConfig {
  bool enabled = true;
  // When true, installs an AppKit local NSEvent monitor (for windowed XelloApp use).
  // Kept false by default so headless CLI and automated tests never require WindowServer.
  bool install_appkit_monitor = false;
  // When true, subscribes to GameController GCKeyboard.coalescedKeyboard events.
  bool enable_gc_keyboard = false;
  KeyboardBindings bindings{};
  GamepadMappingConfig mapping{};
};

using KeystrokeEmitCallback = std::function<void(const XInputKeystroke& keystroke)>;

// Low-latency keyboard-to-Xbox-360 gamepad fallback driver backed by AtomicGamepadSlot.
// Pure C++23 PIMPL header: zero AppKit or GameController headers exposed.
//
// Legacy Wired USB Xbox 360 Controller (XUSB) Caveat:
//   Original wired USB Xbox 360 controllers speak Microsoft's proprietary XUSB protocol rather than
//   standard USB HID Gamepad descriptors, so macOS GameController.framework (GCXboxGamepad) does
//   NOT enumerate them natively. Modern Bluetooth/USB Xbox One S, Xbox Series X|S, Elite Series 2,
//   DualSense, DualShock 4, Switch Pro, and MFi controllers are supported natively via
//   GCInputDriver; users without a supported modern controller automatically fall back to this
//   KeyboardDriver on player slot 0. Legacy wired XUSB support remains cleanly isolated as an
//   optional, out-of-scope secondary user-space IOKit backend behind IInputSystem.
class KeyboardDriver {
 public:
  struct Impl;

  explicit KeyboardDriver(KeyboardDriverConfig config = {});
  ~KeyboardDriver();

  KeyboardDriver(const KeyboardDriver&) = delete;
  KeyboardDriver& operator=(const KeyboardDriver&) = delete;
  KeyboardDriver(KeyboardDriver&&) = delete;
  KeyboardDriver& operator=(KeyboardDriver&&) = delete;

  bool Initialize();
  void Shutdown();
  [[nodiscard]] bool IsInitialized() const noexcept;

  // Programmatic / AppKit keycode ingestion (lock-free atomic bitset + AtomicGamepadSlot update).
  // Returns true if the key state changed.
  bool SetKeyState(std::uint16_t mac_key_code, bool pressed);

  // Ingests a bridged macOS NSEvent* (NSEventTypeKeyDown, NSEventTypeKeyUp,
  // NSEventTypeFlagsChanged). Returns true if the event matched a bound key and updated state.
  bool HandleAppKitKeyEvent(const void* ns_event);

  // Ingests a GameController GCKeyCode (HID usage code) transition.
  bool HandleGCKeyCode(std::int64_t gc_key_code, bool pressed);

  // Releases all currently held keys (e.g., on macOS window focus loss).
  void ResetAllKeys();

  [[nodiscard]] bool IsKeyPressed(std::uint16_t mac_key_code) const noexcept;
  [[nodiscard]] bool IsGuidePressed() const noexcept;

  // Lock-free synchronous snapshot read for slot 0 fallback.
  [[nodiscard]] InputResult GetState(
      XInputState* out_state, std::uint64_t* out_sample_timestamp_ns = nullptr) const noexcept;

  void SetEnabled(bool enabled) noexcept;
  [[nodiscard]] bool IsEnabled() const noexcept;

  void SetBindings(const KeyboardBindings& bindings);
  [[nodiscard]] KeyboardBindings GetBindings() const;

  void SetMappingConfig(const GamepadMappingConfig& config);
  [[nodiscard]] GamepadMappingConfig GetMappingConfig() const;

  void SetGuideButtonCallback(GuideButtonCallback callback);
  void SetKeystrokeCallback(KeystrokeEmitCallback callback);
  void SetKeystrokeRepeatConfig(const KeystrokeRepeatConfig& config);
  [[nodiscard]] KeystrokeRepeatConfig GetKeystrokeRepeatConfig() const;
  [[nodiscard]] bool PollRepeatKeystroke(std::uint64_t now_ns, XInputKeystroke* out_keystroke);

  // Pure helper synthesizing a RawGamepadSample from the current pressed-key state.
  [[nodiscard]] RawGamepadSample SampleCurrentState() const noexcept;

  // Deterministic test helpers constructing real AppKit NSEvent objects to exercise
  // HandleAppKitKeyEvent and focus-resign reset observers end-to-end headless.
  bool DispatchSyntheticAppKitKeyEventForTesting(std::uint16_t mac_key_code, bool key_down,
                                                 bool command_modifier = false);
  bool DispatchSyntheticAppKitFlagsEventForTesting(bool shift_down, bool ctrl_down);
  void PostResignNotificationForTesting(bool window_resign = false);

 private:
  std::shared_ptr<Impl> impl_;
};

}  // namespace xello::hid
