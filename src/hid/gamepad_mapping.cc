// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/hid/gamepad_mapping.h"

#include "xello/base/cvar.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <thread>

namespace xello::hid {

namespace {

constexpr double thumb_max_double = 32767.0;
constexpr double thumb_min_abs_double = 32768.0;
constexpr double trigger_max_double = 255.0;
constexpr float motor_max_float = 65535.0f;
constexpr std::int16_t max_valid_deadzone = 32766;
constexpr std::uint64_t min_keystroke_repeat_interval_ns = 1'000'000ULL;  // 1 ms safety floor

[[nodiscard]] float SanitizeUnitSigned(float value) noexcept {
  if (!std::isfinite(value)) {
    return 0.0f;
  }
  return std::clamp(value, -1.0f, 1.0f);
}

[[nodiscard]] float SanitizeUnitUnsigned(float value) noexcept {
  if (!std::isfinite(value)) {
    return 0.0f;
  }
  return std::clamp(value, 0.0f, 1.0f);
}

[[nodiscard]] double SanitizeResponseExponent(float exponent) noexcept {
  if (!std::isfinite(exponent)) {
    return static_cast<double>(default_response_exponent);
  }
  return static_cast<double>(std::clamp(exponent, min_response_exponent, max_response_exponent));
}

[[nodiscard]] double ApplyResponseCurve(double normalized_mag, double exponent) noexcept {
  const double clamped = std::clamp(normalized_mag, 0.0, 1.0);
  if (clamped <= 0.0) {
    return 0.0;
  }
  if (clamped >= 1.0) {
    return 1.0;
  }
  if (exponent == 1.0) {
    return clamped;
  }
  return std::clamp(std::pow(clamped, exponent), 0.0, 1.0);
}

[[nodiscard]] std::int16_t QuantizeThumbAxis(double normalized) noexcept {
  const double clamped = std::isfinite(normalized) ? std::clamp(normalized, -1.0, 1.0) : 0.0;
  if (clamped >= 0.0) {
    const long scaled = std::lround(clamped * thumb_max_double);
    return static_cast<std::int16_t>(std::clamp(scaled, 0L, static_cast<long>(xinput_thumb_max)));
  }
  const long scaled = std::lround(clamped * thumb_min_abs_double);
  return static_cast<std::int16_t>(std::clamp(scaled, static_cast<long>(xinput_thumb_min), 0L));
}

[[nodiscard]] double ApplyAxialSingleAxis(double axis, double deadzone_norm, double outer_limit,
                                          double exponent) noexcept {
  const double abs_val = std::fabs(axis);
  if (abs_val <= deadzone_norm || outer_limit <= deadzone_norm) {
    return 0.0;
  }
  const double scaled =
      (std::min(abs_val, outer_limit) - deadzone_norm) / (outer_limit - deadzone_norm);
  return std::copysign(ApplyResponseCurve(scaled, exponent), axis);
}

[[nodiscard]] std::uint64_t PackMeta(bool connected, bool guide_pressed,
                                     ControllerKind kind) noexcept {
  std::uint64_t meta = 0U;
  if (connected) {
    meta |= 1ULL << 0U;
  }
  if (guide_pressed) {
    meta |= 1ULL << 1U;
  }
  meta |= (static_cast<std::uint64_t>(kind) & 0xFFULL) << 8U;
  return meta;
}

void PackXInputState(const XInputState& state, std::uint64_t* out_word0,
                     std::uint64_t* out_word1) noexcept {
  static_assert(sizeof(XInputState) == 16U);
  std::array<std::uint64_t, 2U> words{};
  std::memcpy(words.data(), &state, sizeof(XInputState));
  *out_word0 = words[0U];
  *out_word1 = words[1U];
}

[[nodiscard]] XInputState UnpackXInputState(std::uint64_t word0, std::uint64_t word1) noexcept {
  static_assert(sizeof(XInputState) == 16U);
  const std::array<std::uint64_t, 2U> words{word0, word1};
  XInputState state{};
  std::memcpy(&state, words.data(), sizeof(XInputState));
  return state;
}

}  // namespace

void EnsureHidCVarsRegistered() {
  auto& reg = xello::base::CVarRegistry::Instance();
  (void)reg.Register<std::string>("hid", "backend", std::string("gamecontroller"),
                                  "Input backend: gamecontroller, keyboard, or null");
  (void)reg.Register<bool>("hid", "rumble", true,
                           "Enable CoreHaptics / GCDeviceHaptics dual-motor rumble output");
  (void)reg.Register<bool>("hid", "guide_button_enabled", true,
                           "Enable macOS 27 GCControllerHomeButtonSettingsManager Guide capture");
  (void)reg.Register<bool>("hid", "keyboard_enabled", true,
                           "Enable low-latency keyboard-to-gamepad fallback on slot 0");
  (void)reg.Register<std::int64_t>("hid", "left_deadzone",
                                   static_cast<std::int64_t>(xinput_left_thumb_deadzone),
                                   "Left thumbstick deadzone threshold (0..32766)");
  (void)reg.Register<std::int64_t>("hid", "right_deadzone",
                                   static_cast<std::int64_t>(xinput_right_thumb_deadzone),
                                   "Right thumbstick deadzone threshold (0..32766)");
  (void)reg.Register<std::int64_t>("hid", "trigger_threshold",
                                   static_cast<std::int64_t>(xinput_trigger_threshold),
                                   "Analog trigger activation threshold (0..254)");
  (void)reg.Register<bool>("hid", "nintendo_positional_layout", true,
                           "Swap Switch Pro A/B and X/Y to match Xbox 360 physical positions");
  (void)reg.Register<bool>("hid", "impulse_triggers", false,
                           "Synthesize optional Xbox impulse trigger vibration from rumble");
}

GamepadMappingConfig GamepadMappingConfig::FromCVars() {
  EnsureHidCVarsRegistered();
  GamepadMappingConfig config{};
  const auto& reg = xello::base::CVarRegistry::Instance();

  if (const auto left_dz = reg.Get<std::int64_t>("hid.left_deadzone"); left_dz.has_value()) {
    config.left_deadzone = static_cast<std::int16_t>(
        std::clamp(*left_dz, std::int64_t{0}, static_cast<std::int64_t>(max_valid_deadzone)));
  }
  if (const auto right_dz = reg.Get<std::int64_t>("hid.right_deadzone"); right_dz.has_value()) {
    config.right_deadzone = static_cast<std::int16_t>(
        std::clamp(*right_dz, std::int64_t{0}, static_cast<std::int64_t>(max_valid_deadzone)));
  }
  if (const auto trig_thr = reg.Get<std::int64_t>("hid.trigger_threshold"); trig_thr.has_value()) {
    config.trigger_threshold =
        static_cast<std::uint8_t>(std::clamp(*trig_thr, std::int64_t{0}, std::int64_t{254}));
  }
  if (const auto nintendo_pos = reg.Get<bool>("hid.nintendo_positional_layout");
      nintendo_pos.has_value()) {
    config.nintendo_positional_layout = *nintendo_pos;
  }
  return config;
}

RumbleMappingConfig RumbleMappingConfig::FromCVars() {
  EnsureHidCVarsRegistered();
  RumbleMappingConfig config{};
  const auto& reg = xello::base::CVarRegistry::Instance();

  if (const auto rumble = reg.Get<bool>("hid.rumble"); rumble.has_value()) {
    config.enabled = *rumble;
  }
  if (const auto impulse = reg.Get<bool>("hid.impulse_triggers"); impulse.has_value()) {
    config.synthesize_impulse_triggers = *impulse;
  }
  return config;
}

StickResult ApplyStickDeadzone(float raw_x, float raw_y, std::int16_t deadzone, DeadzoneMode mode,
                               float response_exponent, std::int16_t outer_deadzone) noexcept {
  const auto x = static_cast<double>(SanitizeUnitSigned(raw_x));
  const auto y = static_cast<double>(SanitizeUnitSigned(raw_y));
  const double exponent = SanitizeResponseExponent(response_exponent);
  const std::int16_t clamped_dz = std::clamp(deadzone, std::int16_t{0}, max_valid_deadzone);
  const std::int16_t clamped_outer =
      std::clamp(outer_deadzone, std::int16_t{0}, max_valid_outer_deadzone);

  if (mode == DeadzoneMode::kNone || (clamped_dz <= 0 && clamped_outer <= 0 && exponent == 1.0)) {
    return StickResult{
        .x = QuantizeThumbAxis(x),
        .y = QuantizeThumbAxis(y),
    };
  }

  const double dz_norm = static_cast<double>(clamped_dz) / thumb_max_double;
  const double outer_norm = static_cast<double>(clamped_outer) / thumb_max_double;
  const double outer_limit = std::max(dz_norm + 1e-4, 1.0 - outer_norm);

  if (mode == DeadzoneMode::kAxial) {
    return StickResult{
        .x = QuantizeThumbAxis(ApplyAxialSingleAxis(x, dz_norm, outer_limit, exponent)),
        .y = QuantizeThumbAxis(ApplyAxialSingleAxis(y, dz_norm, outer_limit, exponent)),
    };
  }

  // Smooth scaled-radial deadzone & power-law response curve:
  //   - Exact (0, 0) for radial magnitude <= dz_norm (with float32 boundary tolerance).
  //   - Continuous ramp starting smoothly from 0 at the deadzone edge (zero hard-step jump).
  //   - Full unit-circle saturation (+/-32767, -32768) at radial deflection >= outer_limit.
  const double magnitude = std::hypot(x, y);
  if (magnitude <= (dz_norm + 1e-7) || magnitude <= 1e-9) {
    return StickResult{.x = 0, .y = 0};
  }

  const double clamped_mag = std::min(magnitude, outer_limit);
  const double linear_t = (clamped_mag - dz_norm) / (outer_limit - dz_norm);
  const double rescaled_mag = ApplyResponseCurve(linear_t, exponent);
  const double inv_mag = 1.0 / magnitude;
  const double out_x = (x * inv_mag) * rescaled_mag;
  const double out_y = (y * inv_mag) * rescaled_mag;

  return StickResult{
      .x = QuantizeThumbAxis(out_x),
      .y = QuantizeThumbAxis(out_y),
  };
}

std::uint8_t NormalizeTrigger(float raw_value, std::uint8_t threshold,
                              float response_exponent) noexcept {
  const auto clamped = static_cast<double>(SanitizeUnitUnsigned(raw_value));
  const double exponent = SanitizeResponseExponent(response_exponent);
  if (threshold >= 255U) {
    return 0U;
  }
  if (threshold == 0U) {
    const double curved = ApplyResponseCurve(clamped, exponent);
    return static_cast<std::uint8_t>(
        std::clamp(std::lround(curved * trigger_max_double), 0L, 255L));
  }

  const double thr_norm = static_cast<double>(threshold) / trigger_max_double;
  if (clamped <= (thr_norm + 1e-7)) {
    return 0U;
  }

  const double linear_t = (clamped - thr_norm) / (1.0 - thr_norm);
  const double curved = ApplyResponseCurve(linear_t, exponent);
  const long out_byte = std::lround(curved * trigger_max_double);
  return static_cast<std::uint8_t>(std::clamp(out_byte, 0L, 255L));
}

std::uint16_t RemapButtonsForControllerKind(std::uint16_t buttons, ControllerKind kind,
                                            const GamepadMappingConfig& config) noexcept {
  if (kind != ControllerKind::kSwitchPro || !config.nintendo_positional_layout) {
    return buttons;
  }

  constexpr std::uint32_t face_mask =
      static_cast<std::uint32_t>(xinput_button_a) | static_cast<std::uint32_t>(xinput_button_b) |
      static_cast<std::uint32_t>(xinput_button_x) | static_cast<std::uint32_t>(xinput_button_y);
  std::uint32_t remapped = static_cast<std::uint32_t>(buttons) & ~face_mask;
  if ((buttons & xinput_button_a) != 0U) {
    remapped |= xinput_button_b;
  }
  if ((buttons & xinput_button_b) != 0U) {
    remapped |= xinput_button_a;
  }
  if ((buttons & xinput_button_x) != 0U) {
    remapped |= xinput_button_y;
  }
  if ((buttons & xinput_button_y) != 0U) {
    remapped |= xinput_button_x;
  }
  return static_cast<std::uint16_t>(remapped);
}

XInputGamepad ConvertRawSampleToXInputGamepad(const RawGamepadSample& sample,
                                              const GamepadMappingConfig& config) noexcept {
  std::uint32_t buttons = RemapButtonsForControllerKind(sample.buttons, sample.kind, config);

  // Apply optional Xbox Elite Series 2 paddle bindings.
  for (std::size_t i = 0U; i < config.elite_paddle_bindings.size(); ++i) {
    if ((static_cast<std::uint32_t>(sample.elite_paddles) & (1U << i)) != 0U) {
      buttons |= config.elite_paddle_bindings[i];
    }
  }

  // Optional DualSense / DualShock 4 touchpad click -> Back/View convenience mapping.
  if (config.map_touchpad_to_back && sample.touchpad_pressed &&
      (sample.kind == ControllerKind::kDualSense || sample.kind == ControllerKind::kDualShock4)) {
    buttons |= xinput_button_back;
  }

  // Guide button forwarding policy.
  if (config.forward_guide_button_to_guest) {
    if (sample.guide_pressed) {
      buttons |= xinput_button_guide;
    }
  } else {
    buttons &= ~static_cast<std::uint32_t>(xinput_button_guide);
  }

  const StickResult left = ApplyStickDeadzone(
      sample.left_stick_x, sample.left_stick_y, config.left_deadzone, config.deadzone_mode,
      config.left_response_exponent, config.left_outer_deadzone);
  const StickResult right = ApplyStickDeadzone(
      sample.right_stick_x, sample.right_stick_y, config.right_deadzone, config.deadzone_mode,
      config.right_response_exponent, config.right_outer_deadzone);

  XInputGamepad gamepad{};
  gamepad.buttons = static_cast<std::uint16_t>(buttons);
  gamepad.left_trigger = NormalizeTrigger(sample.left_trigger, config.trigger_threshold,
                                          config.trigger_response_exponent);
  gamepad.right_trigger = NormalizeTrigger(sample.right_trigger, config.trigger_threshold,
                                           config.trigger_response_exponent);
  gamepad.thumb_lx = left.x;
  gamepad.thumb_ly = left.y;
  gamepad.thumb_rx = right.x;
  gamepad.thumb_ry = right.y;
  return gamepad;
}

HapticRumbleCommand MapXInputVibrationToHaptics(const XInputVibration& vibration,
                                                const RumbleMappingConfig& config) noexcept {
  HapticRumbleCommand cmd{};
  cmd.left_sharpness = SanitizeUnitUnsigned(config.left_sharpness);
  cmd.right_sharpness = SanitizeUnitUnsigned(config.right_sharpness);

  if (!config.enabled) {
    return cmd;
  }

  const float gain = SanitizeUnitUnsigned(config.master_gain);
  cmd.left_heavy_intensity = SanitizeUnitUnsigned(
      (static_cast<float>(vibration.left_motor_speed) / motor_max_float) * gain);
  cmd.right_light_intensity = SanitizeUnitUnsigned(
      (static_cast<float>(vibration.right_motor_speed) / motor_max_float) * gain);

  if (config.synthesize_impulse_triggers) {
    const float trigger_scale = SanitizeUnitUnsigned(config.impulse_trigger_scale);
    cmd.left_trigger_intensity = SanitizeUnitUnsigned(cmd.left_heavy_intensity * trigger_scale);
    cmd.right_trigger_intensity = SanitizeUnitUnsigned(cmd.right_light_intensity * trigger_scale);
  }

  cmd.active = (cmd.left_heavy_intensity > 0.0f) || (cmd.right_light_intensity > 0.0f) ||
               (cmd.left_trigger_intensity > 0.0f) || (cmd.right_trigger_intensity > 0.0f);
  return cmd;
}

HapticMotorStateMachine::HapticMotorStateMachine(float base_sharpness) noexcept
    : base_sharpness_(SanitizeUnitUnsigned(base_sharpness)),
      last_sent_sharpness_(SanitizeUnitUnsigned(base_sharpness)) {}

HapticMotorAction HapticMotorStateMachine::PlanUpdate(float intensity, float sharpness,
                                                      bool has_player) const noexcept {
  constexpr float rumble_epsilon = 0.0005f;
  HapticMotorAction action{};
  if (disconnected_) {
    return action;
  }

  const float clamped_intensity = SanitizeUnitUnsigned(intensity);
  const float clamped_sharpness =
      std::isfinite(sharpness) ? std::clamp(sharpness, 0.0f, 1.0f) : base_sharpness_;

  // Avoid waking a stopped haptic engine for zero-intensity silence updates.
  if (clamped_intensity <= rumble_epsilon && !player_started_) {
    return action;
  }

  // Suppress redundant CoreHaptics dynamic parameter sends when steady-state intensity and
  // sharpness have not changed appreciably (always allow explicit transition to 0.0 silence).
  if (engine_running_ && player_started_ && has_player && !needs_rebuild_ && has_sent_params_) {
    const bool transitioning_to_zero = (clamped_intensity == 0.0f && last_sent_intensity_ > 0.0f);
    const bool intensity_unchanged =
        std::fabs(clamped_intensity - last_sent_intensity_) <= rumble_epsilon;
    const bool sharpness_unchanged =
        std::fabs(clamped_sharpness - last_sent_sharpness_) <= rumble_epsilon;
    if (!transitioning_to_zero && intensity_unchanged && sharpness_unchanged) {
      return action;
    }
  }

  action.should_rebuild_player = needs_rebuild_ || !has_player;
  action.should_start_engine = !engine_running_;
  action.should_start_player = !player_started_ || action.should_rebuild_player;
  action.should_send_params = true;
  action.intensity = clamped_intensity;
  action.sharpness_delta = std::clamp(clamped_sharpness - base_sharpness_, -1.0f, 1.0f);
  return action;
}

void HapticMotorStateMachine::MarkPlayerReady() noexcept {
  needs_rebuild_ = false;
  player_started_ = false;
  has_sent_params_ = false;
}

void HapticMotorStateMachine::MarkEngineStarted() noexcept {
  engine_running_ = true;
}

void HapticMotorStateMachine::MarkPlayerStarted() noexcept {
  player_started_ = true;
}

void HapticMotorStateMachine::MarkParamsSent(float intensity, float sharpness) noexcept {
  has_sent_params_ = true;
  last_sent_intensity_ = SanitizeUnitUnsigned(intensity);
  last_sent_sharpness_ =
      std::isfinite(sharpness) ? std::clamp(sharpness, 0.0f, 1.0f) : base_sharpness_;
}

void HapticMotorStateMachine::MarkSendFailed() noexcept {
  needs_rebuild_ = true;
  player_started_ = false;
  has_sent_params_ = false;
}

void HapticMotorStateMachine::OnEngineStopped(bool permanent_disconnect) noexcept {
  engine_running_ = false;
  player_started_ = false;
  has_sent_params_ = false;
  if (permanent_disconnect) {
    disconnected_ = true;
  }
}

void HapticMotorStateMachine::OnEngineReset() noexcept {
  engine_running_ = false;
  player_started_ = false;
  needs_rebuild_ = true;
  has_sent_params_ = false;
}

void HapticMotorStateMachine::Reset(float base_sharpness) noexcept {
  base_sharpness_ = SanitizeUnitUnsigned(base_sharpness);
  engine_running_ = false;
  player_started_ = false;
  needs_rebuild_ = false;
  disconnected_ = false;
  has_sent_params_ = false;
  last_sent_intensity_ = 0.0f;
  last_sent_sharpness_ = base_sharpness_;
}

std::uint16_t XInputButtonBitToVirtualKey(std::uint16_t button_bit) noexcept {
  switch (button_bit) {
    case xinput_button_a:
      return xinput_vk_pad_a;
    case xinput_button_b:
      return xinput_vk_pad_b;
    case xinput_button_x:
      return xinput_vk_pad_x;
    case xinput_button_y:
      return xinput_vk_pad_y;
    case xinput_button_right_shoulder:
      return xinput_vk_pad_rshoulder;
    case xinput_button_left_shoulder:
      return xinput_vk_pad_lshoulder;
    case xinput_button_dpad_up:
      return xinput_vk_pad_dpad_up;
    case xinput_button_dpad_down:
      return xinput_vk_pad_dpad_down;
    case xinput_button_dpad_left:
      return xinput_vk_pad_dpad_left;
    case xinput_button_dpad_right:
      return xinput_vk_pad_dpad_right;
    case xinput_button_start:
      return xinput_vk_pad_start;
    case xinput_button_back:
      return xinput_vk_pad_back;
    case xinput_button_left_thumb:
      return xinput_vk_pad_lthumb_press;
    case xinput_button_right_thumb:
      return xinput_vk_pad_rthumb_press;
    default:
      return 0U;
  }
}

std::uint16_t ClassifyThumbstickVirtualKey(std::int16_t x, std::int16_t y, bool right_stick,
                                           std::uint16_t prev_vk, std::int16_t engage_threshold,
                                           std::int16_t release_threshold) noexcept {
  const std::int16_t eng = std::clamp(engage_threshold, std::int16_t{1}, xinput_thumb_max);
  const std::int16_t rel = std::clamp(release_threshold, std::int16_t{1}, eng);
  const std::uint16_t base = right_stick ? xinput_vk_pad_rthumb_up : xinput_vk_pad_lthumb_up;

  bool prev_up = false;
  bool prev_down = false;
  bool prev_right = false;
  bool prev_left = false;
  if (prev_vk >= base && prev_vk < static_cast<std::uint16_t>(base + 8U)) {
    switch (prev_vk - base) {
      case 0U:
        prev_up = true;
        break;
      case 1U:
        prev_down = true;
        break;
      case 2U:
        prev_right = true;
        break;
      case 3U:
        prev_left = true;
        break;
      case 4U:
        prev_up = true;
        prev_left = true;
        break;
      case 5U:
        prev_up = true;
        prev_right = true;
        break;
      case 6U:
        prev_down = true;
        prev_right = true;
        break;
      case 7U:
        prev_down = true;
        prev_left = true;
        break;
      default:
        break;
    }
  }

  const bool left = (x <= -(prev_left ? rel : eng));
  const bool right = (x >= (prev_right ? rel : eng));
  const bool up = (y >= (prev_up ? rel : eng));
  const bool down = (y <= -(prev_down ? rel : eng));
  if (!left && !right && !up && !down) {
    return 0U;
  }
  if (up && left) {
    return static_cast<std::uint16_t>(base + 4U);
  }
  if (up && right) {
    return static_cast<std::uint16_t>(base + 5U);
  }
  if (down && right) {
    return static_cast<std::uint16_t>(base + 6U);
  }
  if (down && left) {
    return static_cast<std::uint16_t>(base + 7U);
  }
  if (up) {
    return static_cast<std::uint16_t>(base + 0U);
  }
  if (down) {
    return static_cast<std::uint16_t>(base + 1U);
  }
  if (right) {
    return static_cast<std::uint16_t>(base + 2U);
  }
  return static_cast<std::uint16_t>(base + 3U);
}

KeystrokeSynthesizer::KeystrokeSynthesizer(KeystrokeRepeatConfig config) noexcept
    : config_(config) {
  if (config_.repeat_interval_ns < min_keystroke_repeat_interval_ns) {
    config_.repeat_interval_ns = min_keystroke_repeat_interval_ns;
  }
}

void KeystrokeSynthesizer::Reset() noexcept {
  prev_buttons_ = 0U;
  prev_left_trigger_down_ = false;
  prev_right_trigger_down_ = false;
  prev_lthumb_vk_ = 0U;
  prev_rthumb_vk_ = 0U;
  held_count_ = 0U;
  next_repeat_ns_ = 0U;
}

void KeystrokeSynthesizer::SetRepeatConfig(const KeystrokeRepeatConfig& config) noexcept {
  config_ = config;
  if (config_.repeat_interval_ns < min_keystroke_repeat_interval_ns) {
    config_.repeat_interval_ns = min_keystroke_repeat_interval_ns;
  }
}

std::uint16_t KeystrokeSynthesizer::active_repeat_vk() const noexcept {
  return (held_count_ > 0U) ? held_vks_[held_count_ - 1U] : 0U;
}

void KeystrokeSynthesizer::RecordKeyDown(std::uint16_t vk, std::uint64_t now_ns) noexcept {
  if (vk == 0U) {
    return;
  }
  // Remove any prior occurrence so the newly pressed key sits at the top of the repeat stack.
  RecordKeyUp(vk, now_ns);
  if (held_count_ >= max_held_vks) {
    for (std::size_t i = 1U; i < max_held_vks; ++i) {
      held_vks_[i - 1U] = held_vks_[i];
    }
    held_count_ = max_held_vks - 1U;
  }
  held_vks_[held_count_++] = vk;
  next_repeat_ns_ = now_ns + config_.initial_delay_ns;
}

void KeystrokeSynthesizer::RecordKeyUp(std::uint16_t vk, std::uint64_t now_ns) noexcept {
  if (vk == 0U || held_count_ == 0U) {
    return;
  }
  for (std::size_t i = 0U; i < held_count_; ++i) {
    if (held_vks_[i] == vk) {
      const bool was_top = (i + 1U == held_count_);
      for (std::size_t j = i + 1U; j < held_count_; ++j) {
        held_vks_[j - 1U] = held_vks_[j];
      }
      --held_count_;
      if (held_count_ == 0U) {
        next_repeat_ns_ = 0U;
      } else if (was_top) {
        next_repeat_ns_ = now_ns + config_.initial_delay_ns;
      }
      return;
    }
  }
}

std::size_t KeystrokeSynthesizer::ProcessGamepadState(
    std::uint8_t user_index, const XInputGamepad& gamepad, std::uint8_t trigger_threshold,
    std::uint64_t now_ns, XInputKeystroke* out_events, std::size_t max_events,
    bool include_triggers_and_sticks) noexcept {
  std::size_t emitted_count = 0U;
  const auto emit = [&](std::uint16_t vk, bool pressed) noexcept {
    if (vk == 0U) {
      return;
    }
    if (pressed) {
      RecordKeyDown(vk, now_ns);
    } else {
      RecordKeyUp(vk, now_ns);
    }
    if (out_events != nullptr && emitted_count < max_events) {
      XInputKeystroke ks{};
      ks.virtual_key = vk;
      ks.flags = pressed ? xinput_keystroke_keydown : xinput_keystroke_keyup;
      ks.user_index = user_index;
      out_events[emitted_count++] = ks;
    }
  };

  const auto changed_buttons = static_cast<std::uint16_t>(prev_buttons_ ^ gamepad.buttons);
  if (changed_buttons != 0U) {
    for (std::uint32_t bit = 0U; bit < 16U; ++bit) {
      const auto mask = static_cast<std::uint16_t>(1U << bit);
      if ((changed_buttons & mask) != 0U) {
        emit(XInputButtonBitToVirtualKey(mask), (gamepad.buttons & mask) != 0U);
      }
    }
    prev_buttons_ = gamepad.buttons;
  }

  if (!include_triggers_and_sticks) {
    return emitted_count;
  }

  const std::uint8_t trig_gate = (trigger_threshold > 0U) ? 0U : xinput_trigger_threshold;
  const bool lt_down = gamepad.left_trigger > trig_gate;
  if (prev_left_trigger_down_ != lt_down) {
    prev_left_trigger_down_ = lt_down;
    emit(xinput_vk_pad_ltrigger, lt_down);
  }
  const bool rt_down = gamepad.right_trigger > trig_gate;
  if (prev_right_trigger_down_ != rt_down) {
    prev_right_trigger_down_ = rt_down;
    emit(xinput_vk_pad_rtrigger, rt_down);
  }

  const std::uint16_t lthumb_vk =
      ClassifyThumbstickVirtualKey(gamepad.thumb_lx, gamepad.thumb_ly, false, prev_lthumb_vk_);
  if (prev_lthumb_vk_ != lthumb_vk) {
    if (prev_lthumb_vk_ != 0U) {
      emit(prev_lthumb_vk_, false);
    }
    if (lthumb_vk != 0U) {
      emit(lthumb_vk, true);
    }
    prev_lthumb_vk_ = lthumb_vk;
  }

  const std::uint16_t rthumb_vk =
      ClassifyThumbstickVirtualKey(gamepad.thumb_rx, gamepad.thumb_ry, true, prev_rthumb_vk_);
  if (prev_rthumb_vk_ != rthumb_vk) {
    if (prev_rthumb_vk_ != 0U) {
      emit(prev_rthumb_vk_, false);
    }
    if (rthumb_vk != 0U) {
      emit(rthumb_vk, true);
    }
    prev_rthumb_vk_ = rthumb_vk;
  }

  return emitted_count;
}

bool KeystrokeSynthesizer::PollRepeat(std::uint8_t user_index, std::uint64_t now_ns,
                                      XInputKeystroke* out_keystroke) noexcept {
  if (!config_.enabled || out_keystroke == nullptr || held_count_ == 0U ||
      now_ns < next_repeat_ns_) {
    return false;
  }
  const std::uint64_t interval =
      std::max<std::uint64_t>(config_.repeat_interval_ns, min_keystroke_repeat_interval_ns);

  XInputKeystroke ks{};
  ks.virtual_key = held_vks_[held_count_ - 1U];
  ks.flags = static_cast<std::uint16_t>(xinput_keystroke_keydown | xinput_keystroke_repeat);
  ks.user_index = user_index;
  *out_keystroke = ks;

  const std::uint64_t advanced = next_repeat_ns_ + interval;
  // Clamp on long polling stalls so resuming never floods stale repeat bursts.
  next_repeat_ns_ = (now_ns >= advanced + interval) ? (now_ns + interval) : advanced;
  return true;
}

std::uint64_t AtomicGamepadSlot::AcquireWriterLock() noexcept {
  std::uint64_t current = seq_.load(std::memory_order_relaxed);
  for (;;) {
    if ((current & 1ULL) != 0U) {
      std::this_thread::yield();
      current = seq_.load(std::memory_order_relaxed);
      continue;
    }
    if (seq_.compare_exchange_weak(current, current + 1ULL, std::memory_order_acquire,
                                   std::memory_order_relaxed)) {
      return current + 2ULL;
    }
  }
}

void AtomicGamepadSlot::ReleaseWriterLock(std::uint64_t next_even_seq) noexcept {
  seq_.store(next_even_seq, std::memory_order_release);
}

bool AtomicGamepadSlot::Publish(const XInputGamepad& gamepad, bool connected, bool guide_pressed,
                                ControllerKind kind, std::uint64_t timestamp_ns) noexcept {
  const std::uint64_t next_seq = AcquireWriterLock();

  const XInputState prev_state = UnpackXInputState(state_word0_.load(std::memory_order_relaxed),
                                                   state_word1_.load(std::memory_order_relaxed));
  const std::uint64_t prev_meta = meta_.load(std::memory_order_relaxed);
  const bool prev_connected = (prev_meta & meta_connected_bit) != 0U;

  XInputState next_state = prev_state;
  const bool changed = (prev_state.gamepad != gamepad) || (prev_connected != connected);
  if (changed) {
    next_state.gamepad = gamepad;
    ++next_state.packet_number;
  }

  std::uint64_t word0 = 0U;
  std::uint64_t word1 = 0U;
  PackXInputState(next_state, &word0, &word1);

  state_word0_.store(word0, std::memory_order_relaxed);
  state_word1_.store(word1, std::memory_order_relaxed);
  meta_.store(PackMeta(connected, guide_pressed, kind), std::memory_order_relaxed);
  timestamp_ns_.store(timestamp_ns, std::memory_order_relaxed);

  ReleaseWriterLock(next_seq);
  return changed;
}

void AtomicGamepadSlot::PublishDisconnected(std::uint64_t timestamp_ns) noexcept {
  (void)Publish(XInputGamepad{}, false, false, ControllerKind::kUnknown, timestamp_ns);
}

void AtomicGamepadSlot::Reset() noexcept {
  const std::uint64_t next_seq = AcquireWriterLock();
  state_word0_.store(0U, std::memory_order_relaxed);
  state_word1_.store(0U, std::memory_order_relaxed);
  meta_.store(0U, std::memory_order_relaxed);
  timestamp_ns_.store(0U, std::memory_order_relaxed);
  ReleaseWriterLock(next_seq);
}

GamepadSlotSnapshot AtomicGamepadSlot::ReadSnapshot() const noexcept {
  for (;;) {
    const std::uint64_t s1 = seq_.load(std::memory_order_acquire);
    if ((s1 & 1ULL) != 0U) {
      std::this_thread::yield();
      continue;
    }

    const std::uint64_t word0 = state_word0_.load(std::memory_order_relaxed);
    const std::uint64_t word1 = state_word1_.load(std::memory_order_relaxed);
    const std::uint64_t meta = meta_.load(std::memory_order_relaxed);
    const std::uint64_t ts = timestamp_ns_.load(std::memory_order_relaxed);

    std::atomic_thread_fence(std::memory_order_acquire);
    const std::uint64_t s2 = seq_.load(std::memory_order_relaxed);
    if (s1 != s2) {
      continue;
    }

    GamepadSlotSnapshot snapshot{};
    snapshot.state = UnpackXInputState(word0, word1);
    snapshot.connected = (meta & meta_connected_bit) != 0U;
    snapshot.guide_pressed = (meta & meta_guide_bit) != 0U;
    snapshot.kind = static_cast<ControllerKind>((meta >> meta_kind_shift) & meta_kind_mask);
    snapshot.timestamp_ns = ts;
    return snapshot;
  }
}

bool AtomicGamepadSlot::IsConnected() const noexcept {
  return (meta_.load(std::memory_order_acquire) & meta_connected_bit) != 0U;
}

ControllerKind AtomicGamepadSlot::Kind() const noexcept {
  const std::uint64_t meta = meta_.load(std::memory_order_acquire);
  return static_cast<ControllerKind>((meta >> meta_kind_shift) & meta_kind_mask);
}

}  // namespace xello::hid
