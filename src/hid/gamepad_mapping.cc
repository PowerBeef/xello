// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/hid/gamepad_mapping.h"

#include "xmetal/base/cvar.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <thread>

namespace xmetal::hid {

namespace {

constexpr float thumb_max_float = 32767.0f;
constexpr float thumb_min_abs_float = 32768.0f;
constexpr float trigger_max_float = 255.0f;
constexpr float motor_max_float = 65535.0f;
constexpr std::int16_t max_valid_deadzone = 32766;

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

[[nodiscard]] std::int16_t QuantizeThumbAxis(float normalized) noexcept {
  const float clamped = SanitizeUnitSigned(normalized);
  if (clamped >= 0.0f) {
    const long scaled = std::lround(clamped * thumb_max_float);
    return static_cast<std::int16_t>(std::clamp(scaled, 0L, static_cast<long>(xinput_thumb_max)));
  }
  const long scaled = std::lround(clamped * thumb_min_abs_float);
  return static_cast<std::int16_t>(std::clamp(scaled, static_cast<long>(xinput_thumb_min), 0L));
}

[[nodiscard]] float ApplyAxialSingleAxis(float axis, float deadzone_norm) noexcept {
  const float abs_val = std::fabs(axis);
  if (abs_val <= deadzone_norm || deadzone_norm >= 1.0f) {
    return 0.0f;
  }
  const float scaled = (abs_val - deadzone_norm) / (1.0f - deadzone_norm);
  return std::copysign(std::clamp(scaled, 0.0f, 1.0f), axis);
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
  auto& reg = xmetal::base::CVarRegistry::Instance();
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
  const auto& reg = xmetal::base::CVarRegistry::Instance();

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
  const auto& reg = xmetal::base::CVarRegistry::Instance();

  if (const auto rumble = reg.Get<bool>("hid.rumble"); rumble.has_value()) {
    config.enabled = *rumble;
  }
  if (const auto impulse = reg.Get<bool>("hid.impulse_triggers"); impulse.has_value()) {
    config.synthesize_impulse_triggers = *impulse;
  }
  return config;
}

StickResult ApplyStickDeadzone(float raw_x, float raw_y, std::int16_t deadzone,
                               DeadzoneMode mode) noexcept {
  const float x = SanitizeUnitSigned(raw_x);
  const float y = SanitizeUnitSigned(raw_y);

  if (mode == DeadzoneMode::kNone || deadzone <= 0) {
    return StickResult{
        .x = QuantizeThumbAxis(x),
        .y = QuantizeThumbAxis(y),
    };
  }

  const std::int16_t clamped_dz = std::clamp(deadzone, std::int16_t{0}, max_valid_deadzone);
  const float dz_norm = static_cast<float>(clamped_dz) / thumb_max_float;

  if (mode == DeadzoneMode::kAxial) {
    return StickResult{
        .x = QuantizeThumbAxis(ApplyAxialSingleAxis(x, dz_norm)),
        .y = QuantizeThumbAxis(ApplyAxialSingleAxis(y, dz_norm)),
    };
  }

  // Standard Xbox 360 radial deadzone with smooth linear rescaling onto (0, 1].
  const float magnitude = std::hypot(x, y);
  if (magnitude <= dz_norm || magnitude <= std::numeric_limits<float>::epsilon()) {
    return StickResult{.x = 0, .y = 0};
  }

  const float clamped_mag = std::min(magnitude, 1.0f);
  const float rescaled_mag = (clamped_mag - dz_norm) / (1.0f - dz_norm);
  const float inv_mag = 1.0f / magnitude;
  const float out_x = (x * inv_mag) * rescaled_mag;
  const float out_y = (y * inv_mag) * rescaled_mag;

  return StickResult{
      .x = QuantizeThumbAxis(out_x),
      .y = QuantizeThumbAxis(out_y),
  };
}

std::uint8_t NormalizeTrigger(float raw_value, std::uint8_t threshold) noexcept {
  const float clamped = SanitizeUnitUnsigned(raw_value);
  const auto raw_byte =
      static_cast<std::uint8_t>(std::clamp(std::lround(clamped * trigger_max_float), 0L, 255L));
  if (threshold == 0U) {
    return raw_byte;
  }
  if (threshold >= 255U || raw_byte <= threshold) {
    return 0U;
  }

  const float thr_norm = static_cast<float>(threshold) / trigger_max_float;
  const float rescaled = (clamped - thr_norm) / (1.0f - thr_norm);
  const long out_byte = std::lround(std::clamp(rescaled, 0.0f, 1.0f) * trigger_max_float);
  return static_cast<std::uint8_t>(std::clamp(out_byte, 1L, 255L));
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

  const StickResult left = ApplyStickDeadzone(sample.left_stick_x, sample.left_stick_y,
                                              config.left_deadzone, config.deadzone_mode);
  const StickResult right = ApplyStickDeadzone(sample.right_stick_x, sample.right_stick_y,
                                               config.right_deadzone, config.deadzone_mode);

  XInputGamepad gamepad{};
  gamepad.buttons = static_cast<std::uint16_t>(buttons);
  gamepad.left_trigger = NormalizeTrigger(sample.left_trigger, config.trigger_threshold);
  gamepad.right_trigger = NormalizeTrigger(sample.right_trigger, config.trigger_threshold);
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
    : base_sharpness_(SanitizeUnitUnsigned(base_sharpness)) {}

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
}

void HapticMotorStateMachine::MarkEngineStarted() noexcept {
  engine_running_ = true;
}

void HapticMotorStateMachine::MarkPlayerStarted() noexcept {
  player_started_ = true;
}

void HapticMotorStateMachine::MarkSendFailed() noexcept {
  needs_rebuild_ = true;
  player_started_ = false;
}

void HapticMotorStateMachine::OnEngineStopped(bool permanent_disconnect) noexcept {
  engine_running_ = false;
  player_started_ = false;
  if (permanent_disconnect) {
    disconnected_ = true;
  }
}

void HapticMotorStateMachine::OnEngineReset() noexcept {
  engine_running_ = false;
  player_started_ = false;
  needs_rebuild_ = true;
}

void HapticMotorStateMachine::Reset(float base_sharpness) noexcept {
  base_sharpness_ = SanitizeUnitUnsigned(base_sharpness);
  engine_running_ = false;
  player_started_ = false;
  needs_rebuild_ = false;
  disconnected_ = false;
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

}  // namespace xmetal::hid
