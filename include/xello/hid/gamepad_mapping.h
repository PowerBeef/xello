// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/xinput_state.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <string_view>

namespace xello::hid {

// Standard Xbox 360 XInput deadzone & trigger thresholds (XInput.h canonical values).
inline constexpr std::int16_t xinput_left_thumb_deadzone = 7849;
inline constexpr std::int16_t xinput_right_thumb_deadzone = 8689;
inline constexpr std::uint8_t xinput_trigger_threshold = 30U;

// Signed 16-bit XInput thumbstick axis limits and calibration bounds.
inline constexpr std::int16_t xinput_thumb_max = 32767;
inline constexpr std::int16_t xinput_thumb_min = -32768;
inline constexpr std::int16_t max_valid_outer_deadzone = 16383;
inline constexpr float min_response_exponent = 0.25f;
inline constexpr float max_response_exponent = 4.0f;
inline constexpr float default_response_exponent = 1.0f;

// Standard Xbox 360 XAM keystroke auto-repeat timing & thumbstick digital thresholds.
inline constexpr std::uint64_t default_keystroke_initial_delay_ns = 400'000'000ULL;    // 400 ms
inline constexpr std::uint64_t default_keystroke_repeat_interval_ns = 100'000'000ULL;  // 100 ms
inline constexpr std::int16_t default_thumbstick_vk_engage = 16384;   // 50% deflection
inline constexpr std::int16_t default_thumbstick_vk_release = 12288;  // 37.5% hysteresis

// Default CoreHaptics sharpness profiles matching Xbox 360 dual eccentric motors:
//   - Left handle: heavy low-frequency motor (low sharpness = deep rumble)
//   - Right handle: light high-frequency motor (high sharpness = crisp buzz)
inline constexpr float default_left_rumble_sharpness = 0.15f;
inline constexpr float default_right_rumble_sharpness = 0.85f;

// Standard Xbox 360 XINPUT_KEYSTROKE virtual key codes (VK_PAD_*).
inline constexpr std::uint16_t xinput_vk_pad_a = 0x5800U;
inline constexpr std::uint16_t xinput_vk_pad_b = 0x5801U;
inline constexpr std::uint16_t xinput_vk_pad_x = 0x5802U;
inline constexpr std::uint16_t xinput_vk_pad_y = 0x5803U;
inline constexpr std::uint16_t xinput_vk_pad_rshoulder = 0x5804U;
inline constexpr std::uint16_t xinput_vk_pad_lshoulder = 0x5805U;
inline constexpr std::uint16_t xinput_vk_pad_ltrigger = 0x5806U;
inline constexpr std::uint16_t xinput_vk_pad_rtrigger = 0x5807U;
inline constexpr std::uint16_t xinput_vk_pad_dpad_up = 0x5810U;
inline constexpr std::uint16_t xinput_vk_pad_dpad_down = 0x5811U;
inline constexpr std::uint16_t xinput_vk_pad_dpad_left = 0x5812U;
inline constexpr std::uint16_t xinput_vk_pad_dpad_right = 0x5813U;
inline constexpr std::uint16_t xinput_vk_pad_start = 0x5814U;
inline constexpr std::uint16_t xinput_vk_pad_back = 0x5815U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_press = 0x5816U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_press = 0x5817U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_up = 0x5820U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_down = 0x5821U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_right = 0x5822U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_left = 0x5823U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_upleft = 0x5824U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_upright = 0x5825U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_downright = 0x5826U;
inline constexpr std::uint16_t xinput_vk_pad_lthumb_downleft = 0x5827U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_up = 0x5830U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_down = 0x5831U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_right = 0x5832U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_left = 0x5833U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_upleft = 0x5834U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_upright = 0x5835U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_downright = 0x5836U;
inline constexpr std::uint16_t xinput_vk_pad_rthumb_downleft = 0x5837U;

// Identified controller hardware family.
enum class ControllerKind : std::uint8_t {
  kUnknown = 0U,
  kXbox = 1U,
  kDualSense = 2U,
  kDualShock4 = 3U,
  kSwitchPro = 4U,
  kMFi = 5U,
  kKeyboard = 6U,
};

[[nodiscard]] constexpr std::string_view ControllerKindName(ControllerKind kind) noexcept {
  switch (kind) {
    case ControllerKind::kUnknown:
      return "Unknown";
    case ControllerKind::kXbox:
      return "Xbox";
    case ControllerKind::kDualSense:
      return "DualSense";
    case ControllerKind::kDualShock4:
      return "DualShock 4";
    case ControllerKind::kSwitchPro:
      return "Switch Pro";
    case ControllerKind::kMFi:
      return "MFi";
    case ControllerKind::kKeyboard:
      return "Keyboard";
  }
  return "Unknown";
}

// Stick deadzone curve selection.
enum class DeadzoneMode : std::uint8_t {
  kRadial = 0U,
  kAxial = 1U,
  kNone = 2U,
};

// Normalized raw gamepad input snapshot produced by a native backend (GameController or Keyboard).
// Axes are normalized to [-1.0, 1.0] (+Y = up) and triggers to [0.0, 1.0].
struct RawGamepadSample {
  std::uint16_t buttons = 0U;
  std::uint8_t elite_paddles = 0U;  // Bits 0..3 correspond to Xbox Elite paddles 1..4.
  bool guide_pressed = false;
  bool share_pressed = false;
  bool touchpad_pressed = false;
  float left_stick_x = 0.0f;
  float left_stick_y = 0.0f;
  float right_stick_x = 0.0f;
  float right_stick_y = 0.0f;
  float left_trigger = 0.0f;
  float right_trigger = 0.0f;
  ControllerKind kind = ControllerKind::kUnknown;

  [[nodiscard]] constexpr bool operator==(const RawGamepadSample&) const noexcept = default;
};

// Configurable deadzone, response curve, trigger threshold, and per-controller remapping policy.
// Defaults to 0 (raw 1:1 Xbox 360 hardware parity so titles apply their own native deadzones
// without double-deadzoning; users can explicitly configure non-zero values via CVars/Settings).
struct GamepadMappingConfig {
  std::int16_t left_deadzone = 0;
  std::int16_t right_deadzone = 0;
  std::uint8_t trigger_threshold = 0U;
  DeadzoneMode deadzone_mode = DeadzoneMode::kRadial;
  // Smooth power-law response curve exponents (1.0 = linear scaled radial; >1.0 yields finer
  // precision near the deadzone edge for racing steering & aiming while preserving exact 0 inside
  // the deadzone and full +/-32767 saturation at deflection 1.0).
  float left_response_exponent = default_response_exponent;
  float right_response_exponent = default_response_exponent;
  // Optional outer saturation deadzone margin (0..16383; 0 saturates at radial deflection 1.0).
  std::int16_t left_outer_deadzone = 0;
  std::int16_t right_outer_deadzone = 0;
  // Smooth power-law response curve exponent for analog triggers (1.0 = linear [0..255]).
  float trigger_response_exponent = default_response_exponent;
  // When true, Nintendo Switch Pro face buttons are transposed (A<->B, X<->Y) so physical
  // diamond positions match the Xbox 360 layout (bottom=A, right=B, left=X, top=Y).
  bool nintendo_positional_layout = true;
  // When false (default), Guide/Home is handled by the emulator overlay and masked out of
  // XInputGamepad::buttons; when true, it is forwarded via xinput_button_guide.
  bool forward_guide_button_to_guest = false;
  // When true, DualSense/DualShock 4 touchpad clicks also trigger XInput Back/View.
  bool map_touchpad_to_back = true;
  // Optional XInput button masks bound to Xbox Elite Series 2 paddles 1..4.
  std::array<std::uint16_t, 4U> elite_paddle_bindings = {0U, 0U, 0U, 0U};

  [[nodiscard]] constexpr bool operator==(const GamepadMappingConfig&) const noexcept = default;

  // Reads current deadzone & mapping overrides from CVarRegistry (hid.left_deadzone,
  // hid.right_deadzone, hid.trigger_threshold, hid.nintendo_positional_layout).
  [[nodiscard]] static GamepadMappingConfig FromCVars();
};

// Quantized 2D XInput thumbstick output.
struct StickResult {
  std::int16_t x = 0;
  std::int16_t y = 0;

  [[nodiscard]] constexpr bool operator==(const StickResult&) const noexcept = default;
};

// Continuous CoreHaptics / GCDeviceHaptics motor command synthesized from XInputVibration.
struct HapticRumbleCommand {
  float left_heavy_intensity = 0.0f;
  float right_light_intensity = 0.0f;
  float left_sharpness = default_left_rumble_sharpness;
  float right_sharpness = default_right_rumble_sharpness;
  float left_trigger_intensity = 0.0f;
  float right_trigger_intensity = 0.0f;
  bool active = false;

  [[nodiscard]] constexpr bool operator==(const HapticRumbleCommand&) const noexcept = default;
};

// Configuration for mapping XInput dual-motor rumble to CoreHaptics dynamic parameters.
struct RumbleMappingConfig {
  bool enabled = true;
  float master_gain = 1.0f;
  float left_sharpness = default_left_rumble_sharpness;
  float right_sharpness = default_right_rumble_sharpness;
  bool synthesize_impulse_triggers = false;
  float impulse_trigger_scale = 0.35f;

  [[nodiscard]] constexpr bool operator==(const RumbleMappingConfig&) const noexcept = default;

  // Reads current rumble overrides from CVarRegistry (hid.rumble, hid.impulse_triggers).
  [[nodiscard]] static RumbleMappingConfig FromCVars();
};

// Registers all HID subsystem CVars (idempotent; safe to call after CVarRegistry::ResetForTesting).
void EnsureHidCVarsRegistered();

// Pure C++23 deadzone, response curve, trigger, button-remap, and rumble math functions.
[[nodiscard]] StickResult ApplyStickDeadzone(float raw_x, float raw_y, std::int16_t deadzone,
                                             DeadzoneMode mode = DeadzoneMode::kRadial,
                                             float response_exponent = default_response_exponent,
                                             std::int16_t outer_deadzone = 0) noexcept;

[[nodiscard]] std::uint8_t NormalizeTrigger(
    float raw_value, std::uint8_t threshold = 0U,
    float response_exponent = default_response_exponent) noexcept;

[[nodiscard]] std::uint16_t RemapButtonsForControllerKind(
    std::uint16_t buttons, ControllerKind kind, const GamepadMappingConfig& config = {}) noexcept;

[[nodiscard]] XInputGamepad ConvertRawSampleToXInputGamepad(
    const RawGamepadSample& sample, const GamepadMappingConfig& config = {}) noexcept;

[[nodiscard]] HapticRumbleCommand MapXInputVibrationToHaptics(
    const XInputVibration& vibration, const RumbleMappingConfig& config = {}) noexcept;

// Planned action emitted by HapticMotorStateMachine for a CoreHaptics continuous motor channel.
struct HapticMotorAction {
  bool should_rebuild_player = false;
  bool should_start_engine = false;
  bool should_start_player = false;
  bool should_send_params = false;
  float intensity = 0.0f;
  float sharpness_delta = 0.0f;

  [[nodiscard]] constexpr bool operator==(const HapticMotorAction&) const noexcept = default;
};

// Pure C++23 continuous-player state machine driving each CoreHaptics CHHapticEngine +
// CHHapticAdvancedPatternPlayer channel (lazy start, continuous CHHapticDynamicParameter updates
// without stop/restart stutter, and clean resetHandler / stoppedHandler recovery).
class HapticMotorStateMachine {
 public:
  explicit HapticMotorStateMachine(float base_sharpness = default_left_rumble_sharpness) noexcept;

  [[nodiscard]] HapticMotorAction PlanUpdate(float intensity, float sharpness,
                                             bool has_player) const noexcept;

  void MarkPlayerReady() noexcept;
  void MarkEngineStarted() noexcept;
  void MarkPlayerStarted() noexcept;
  void MarkParamsSent(float intensity, float sharpness) noexcept;
  void MarkSendFailed() noexcept;
  void OnEngineStopped(bool permanent_disconnect) noexcept;
  void OnEngineReset() noexcept;
  void Reset(float base_sharpness) noexcept;

  [[nodiscard]] float base_sharpness() const noexcept { return base_sharpness_; }
  [[nodiscard]] bool is_engine_running() const noexcept { return engine_running_; }
  [[nodiscard]] bool is_player_started() const noexcept { return player_started_; }
  [[nodiscard]] bool needs_rebuild() const noexcept { return needs_rebuild_; }
  [[nodiscard]] bool is_disconnected() const noexcept { return disconnected_; }
  [[nodiscard]] bool has_sent_params() const noexcept { return has_sent_params_; }
  [[nodiscard]] float last_sent_intensity() const noexcept { return last_sent_intensity_; }
  [[nodiscard]] float last_sent_sharpness() const noexcept { return last_sent_sharpness_; }

 private:
  float base_sharpness_ = default_left_rumble_sharpness;
  bool engine_running_ = false;
  bool player_started_ = false;
  bool needs_rebuild_ = false;
  bool disconnected_ = false;
  bool has_sent_params_ = false;
  float last_sent_intensity_ = 0.0f;
  float last_sent_sharpness_ = default_left_rumble_sharpness;
};

// Maps a single XInput button mask bit to its Xbox 360 VK_PAD_* virtual key code (0 if unmapped).
[[nodiscard]] std::uint16_t XInputButtonBitToVirtualKey(std::uint16_t button_bit) noexcept;

// Classifies an XInput thumbstick position into its 8-way VK_PAD_LTHUMB_* / VK_PAD_RTHUMB_* code
// with optional Schmitt-trigger hysteresis against `prev_vk` to prevent menu edge chatter.
[[nodiscard]] std::uint16_t ClassifyThumbstickVirtualKey(
    std::int16_t x, std::int16_t y, bool right_stick, std::uint16_t prev_vk = 0U,
    std::int16_t engage_threshold = default_thumbstick_vk_engage,
    std::int16_t release_threshold = default_thumbstick_vk_release) noexcept;

// Auto-repeat cadence configuration for held Xbox 360 menu controls (D-pad, thumbsticks, buttons).
struct KeystrokeRepeatConfig {
  std::uint64_t initial_delay_ns = default_keystroke_initial_delay_ns;
  std::uint64_t repeat_interval_ns = default_keystroke_repeat_interval_ns;
  bool enabled = true;

  [[nodiscard]] constexpr bool operator==(const KeystrokeRepeatConfig&) const noexcept = default;
};

// Zero-allocation per-player VK_PAD_* keystroke synthesizer with edge KEYDOWN/KEYUP detection,
// thumbstick Schmitt-trigger hysteresis, and authentic Xbox 360 XAM auto-repeat timing
// (XINPUT_KEYSTROKE_KEYDOWN | XINPUT_KEYSTROKE_REPEAT after 400 ms initial delay, 100 ms interval).
class KeystrokeSynthesizer {
 public:
  KeystrokeSynthesizer() noexcept = default;
  explicit KeystrokeSynthesizer(KeystrokeRepeatConfig config) noexcept;

  // Diffs `gamepad` against the previously observed state for `user_index`, writing edge
  // KEYDOWN/KEYUP events into `out_events` (up to `max_events`) and updating held-key repeat state.
  // Returns the number of events written.
  std::size_t ProcessGamepadState(std::uint8_t user_index, const XInputGamepad& gamepad,
                                  std::uint8_t trigger_threshold, std::uint64_t now_ns,
                                  XInputKeystroke* out_events, std::size_t max_events,
                                  bool include_triggers_and_sticks = true) noexcept;

  // Polls for a due auto-repeat keystroke (`KEYDOWN | REPEAT`) for the most recently held VK_PAD_*.
  // Returns true and populates `out_keystroke` if a repeat fired at `now_ns`.
  [[nodiscard]] bool PollRepeat(std::uint8_t user_index, std::uint64_t now_ns,
                                XInputKeystroke* out_keystroke) noexcept;

  void Reset() noexcept;
  void SetRepeatConfig(const KeystrokeRepeatConfig& config) noexcept;
  [[nodiscard]] KeystrokeRepeatConfig repeat_config() const noexcept { return config_; }
  [[nodiscard]] std::uint16_t active_repeat_vk() const noexcept;
  [[nodiscard]] std::size_t held_key_count() const noexcept { return held_count_; }

 private:
  static constexpr std::size_t max_held_vks = 24U;

  void RecordKeyDown(std::uint16_t vk, std::uint64_t now_ns) noexcept;
  void RecordKeyUp(std::uint16_t vk, std::uint64_t now_ns) noexcept;

  KeystrokeRepeatConfig config_{};
  std::uint16_t prev_buttons_ = 0U;
  bool prev_left_trigger_down_ = false;
  bool prev_right_trigger_down_ = false;
  std::uint16_t prev_lthumb_vk_ = 0U;
  std::uint16_t prev_rthumb_vk_ = 0U;

  std::array<std::uint16_t, max_held_vks> held_vks_{};
  std::size_t held_count_ = 0U;
  std::uint64_t next_repeat_ns_ = 0U;
};

// Coherent snapshot returned by AtomicGamepadSlot::ReadSnapshot().
struct GamepadSlotSnapshot {
  XInputState state{};
  bool connected = false;
  bool guide_pressed = false;
  ControllerKind kind = ControllerKind::kUnknown;
  std::uint64_t timestamp_ns = 0U;

  [[nodiscard]] constexpr bool operator==(const GamepadSlotSnapshot&) const noexcept = default;
};

// Lock-free, cache-line-aligned (128 B Apple Silicon granule) atomic gamepad slot.
// Uses a data-race-free atomic-word seqlock so GameController / Keyboard callbacks publish
// instantaneously and guest XamInputGetState reads complete in nanoseconds with zero locks.
class alignas(128) AtomicGamepadSlot {
 public:
  AtomicGamepadSlot() noexcept = default;
  ~AtomicGamepadSlot() = default;

  AtomicGamepadSlot(const AtomicGamepadSlot&) = delete;
  AtomicGamepadSlot& operator=(const AtomicGamepadSlot&) = delete;
  AtomicGamepadSlot(AtomicGamepadSlot&&) = delete;
  AtomicGamepadSlot& operator=(AtomicGamepadSlot&&) = delete;

  // Publishes a new gamepad state. Increments packet_number automatically when gamepad state
  // or connectivity changes. Returns true if the packet_number was incremented.
  bool Publish(const XInputGamepad& gamepad, bool connected, bool guide_pressed,
               ControllerKind kind, std::uint64_t timestamp_ns) noexcept;

  // Marks the slot disconnected and zeroes the gamepad state.
  void PublishDisconnected(std::uint64_t timestamp_ns) noexcept;

  // Resets the slot to initial disconnected state (packet_number = 0).
  void Reset() noexcept;

  // Lock-free coherent snapshot read suitable for hot synchronous guest XamInputGetState calls.
  [[nodiscard]] GamepadSlotSnapshot ReadSnapshot() const noexcept;

  // Fast connectivity probe without unpacking full state.
  [[nodiscard]] bool IsConnected() const noexcept;

  [[nodiscard]] ControllerKind Kind() const noexcept;

 private:
  static constexpr std::uint64_t meta_connected_bit = 1ULL << 0U;
  static constexpr std::uint64_t meta_guide_bit = 1ULL << 1U;
  static constexpr std::uint64_t meta_kind_shift = 8U;
  static constexpr std::uint64_t meta_kind_mask = 0xFFULL;

  [[nodiscard]] std::uint64_t AcquireWriterLock() noexcept;
  void ReleaseWriterLock(std::uint64_t next_even_seq) noexcept;

  std::atomic<std::uint64_t> seq_{0U};
  std::atomic<std::uint64_t> state_word0_{0U};
  std::atomic<std::uint64_t> state_word1_{0U};
  std::atomic<std::uint64_t> meta_{0U};
  std::atomic<std::uint64_t> timestamp_ns_{0U};
};

static_assert(alignof(AtomicGamepadSlot) == 128U);
static_assert(sizeof(AtomicGamepadSlot) == 128U);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

}  // namespace xello::hid
