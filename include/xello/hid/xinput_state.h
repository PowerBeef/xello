// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <type_traits>

namespace xello::hid {

inline constexpr std::uint32_t max_input_users = 4U;
inline constexpr std::uint32_t user_index_any = 0x000000FFU;

// Xbox 360 XINPUT_GAMEPAD_* button bitmasks.
inline constexpr std::uint16_t xinput_button_dpad_up = 0x0001U;
inline constexpr std::uint16_t xinput_button_dpad_down = 0x0002U;
inline constexpr std::uint16_t xinput_button_dpad_left = 0x0004U;
inline constexpr std::uint16_t xinput_button_dpad_right = 0x0008U;
inline constexpr std::uint16_t xinput_button_start = 0x0010U;
inline constexpr std::uint16_t xinput_button_back = 0x0020U;
inline constexpr std::uint16_t xinput_button_left_thumb = 0x0040U;
inline constexpr std::uint16_t xinput_button_right_thumb = 0x0080U;
inline constexpr std::uint16_t xinput_button_left_shoulder = 0x0100U;
inline constexpr std::uint16_t xinput_button_right_shoulder = 0x0200U;
inline constexpr std::uint16_t xinput_button_guide = 0x0400U;
inline constexpr std::uint16_t xinput_button_a = 0x1000U;
inline constexpr std::uint16_t xinput_button_b = 0x2000U;
inline constexpr std::uint16_t xinput_button_x = 0x4000U;
inline constexpr std::uint16_t xinput_button_y = 0x8000U;
inline constexpr std::uint16_t xinput_button_standard_mask = 0xF3FFU;

// Xbox 360 XInput device & capability constants.
inline constexpr std::uint8_t xinput_devtype_gamepad = 0x01U;
inline constexpr std::uint8_t xinput_devsubtype_gamepad = 0x01U;
inline constexpr std::uint32_t xinput_flag_gamepad = 0x00000001U;
inline constexpr std::uint32_t xinput_flag_keyboard = 0x00000002U;
inline constexpr std::uint16_t xinput_caps_ffb_supported = 0x0001U;

// Xbox 360 XInput keystroke flag bits.
inline constexpr std::uint16_t xinput_keystroke_keydown = 0x0001U;
inline constexpr std::uint16_t xinput_keystroke_keyup = 0x0002U;
inline constexpr std::uint16_t xinput_keystroke_repeat = 0x0004U;

// Exact Xbox 360 XAM / Win32 XInput return status codes.
enum class InputResult : std::uint32_t {
  kSuccess = 0x00000000U,
  kNotSupported = 0x00000032U,
  kInvalidParameter = 0x00000057U,
  kDeviceNotConnected = 0x0000048FU,
  kEmpty = 0x000010D2U,
};

struct XInputGamepad {
  std::uint16_t buttons = 0U;
  std::uint8_t left_trigger = 0U;
  std::uint8_t right_trigger = 0U;
  std::int16_t thumb_lx = 0;
  std::int16_t thumb_ly = 0;
  std::int16_t thumb_rx = 0;
  std::int16_t thumb_ry = 0;

  [[nodiscard]] constexpr bool operator==(const XInputGamepad&) const noexcept = default;
};

struct XInputState {
  std::uint32_t packet_number = 0U;
  XInputGamepad gamepad{};

  [[nodiscard]] constexpr bool operator==(const XInputState&) const noexcept = default;
};

struct XInputVibration {
  std::uint16_t left_motor_speed = 0U;
  std::uint16_t right_motor_speed = 0U;

  [[nodiscard]] constexpr bool operator==(const XInputVibration&) const noexcept = default;
};

struct XInputCapabilities {
  std::uint8_t type = xinput_devtype_gamepad;
  std::uint8_t sub_type = xinput_devsubtype_gamepad;
  std::uint16_t flags = 0U;
  XInputGamepad gamepad{};
  XInputVibration vibration{};

  [[nodiscard]] constexpr bool operator==(const XInputCapabilities&) const noexcept = default;
};

struct XInputKeystroke {
  std::uint16_t virtual_key = 0U;
  std::uint16_t unicode = 0U;
  std::uint16_t flags = 0U;
  std::uint8_t user_index = 0U;
  std::uint8_t hid_code = 0U;

  [[nodiscard]] constexpr bool operator==(const XInputKeystroke&) const noexcept = default;
};

static_assert(sizeof(XInputGamepad) == 12U);
static_assert(sizeof(XInputState) == 16U);
static_assert(sizeof(XInputVibration) == 4U);
static_assert(sizeof(XInputCapabilities) == 20U);
static_assert(sizeof(XInputKeystroke) == 8U);
static_assert(std::is_trivially_copyable_v<XInputGamepad>);
static_assert(std::is_trivially_copyable_v<XInputState>);
static_assert(std::is_trivially_copyable_v<XInputVibration>);
static_assert(std::is_trivially_copyable_v<XInputCapabilities>);
static_assert(std::is_trivially_copyable_v<XInputKeystroke>);

}  // namespace xello::hid
