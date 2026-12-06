// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/gc_driver.h"
#include "xello/hid/input_system.h"
#include "xello/hid/keyboard_driver.h"
#include "xello/hid/mac_input_system.h"
#include "xello/hid/xinput_state.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

using xello::hid::AdaptiveTriggerConfig;
using xello::hid::AdaptiveTriggerMode;
using xello::hid::AtomicGamepadSlot;
using xello::hid::BatteryState;
using xello::hid::ConnectedControllerInfo;
using xello::hid::ControllerKind;
using xello::hid::ControllerKindName;
using xello::hid::DeadzoneMode;
using xello::hid::GamepadMappingConfig;
using xello::hid::GamepadSlotSnapshot;
using xello::hid::GCDriverConfig;
using xello::hid::GCInputDriver;
using xello::hid::GuideButtonAction;
using xello::hid::GuideButtonActionName;
using xello::hid::HapticMotorAction;
using xello::hid::HapticMotorStateMachine;
using xello::hid::HapticRumbleCommand;
using xello::hid::InputLatencyStats;
using xello::hid::InputResult;
using xello::hid::KeyboardBindings;
using xello::hid::KeyboardDriver;
using xello::hid::KeyboardDriverConfig;
using xello::hid::MacInputConfig;
using xello::hid::MacInputSystem;
using xello::hid::NullInputSystem;
using xello::hid::RawGamepadSample;
using xello::hid::RumbleMappingConfig;
using xello::hid::StickResult;
using xello::hid::XInputCapabilities;
using xello::hid::XInputGamepad;
using xello::hid::XInputKeystroke;
using xello::hid::XInputState;
using xello::hid::XInputVibration;

TEST_CASE("HID deadzone curves and trigger normalization match Xbox 360 thresholds",
          "[hid][mapping]") {
  SECTION("Radial deadzone suppresses noise inside threshold and rescales cleanly to full range") {
    // Inside left stick deadzone (7849 / 32767 ~= 0.23954).
    const StickResult inside = xello::hid::ApplyStickDeadzone(
        0.15f, -0.15f, xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(inside.x == 0);
    REQUIRE(inside.y == 0);

    // Exactly on threshold boundary.
    const float exact_dz = static_cast<float>(xello::hid::xinput_left_thumb_deadzone) / 32767.0f;
    const StickResult boundary = xello::hid::ApplyStickDeadzone(
        exact_dz, 0.0f, xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(boundary.x == 0);
    REQUIRE(boundary.y == 0);

    // Just outside deadzone produces small non-zero positive value.
    const StickResult outside = xello::hid::ApplyStickDeadzone(
        exact_dz + 0.05f, 0.0f, xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(outside.x > 0);
    REQUIRE(outside.y == 0);

    // Full positive and negative cardinal deflections saturate to exact int16 limits.
    const StickResult full_pos = xello::hid::ApplyStickDeadzone(
        1.0f, 0.0f, xello::hid::xinput_right_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(full_pos.x == xello::hid::xinput_thumb_max);
    REQUIRE(full_pos.y == 0);

    const StickResult full_neg = xello::hid::ApplyStickDeadzone(
        0.0f, -1.0f, xello::hid::xinput_right_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(full_neg.x == 0);
    REQUIRE(full_neg.y == xello::hid::xinput_thumb_min);

    // Diagonal beyond unit circle is clamped cleanly to unit circle radius.
    const StickResult diag = xello::hid::ApplyStickDeadzone(
        1.0f, 1.0f, xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    const double diag_mag = std::hypot(static_cast<double>(diag.x), static_cast<double>(diag.y));
    REQUIRE(diag_mag == Catch::Approx(32767.0).margin(2.0));
    REQUIRE(diag.x == diag.y);
  }

  SECTION("Axial deadzone filters X and Y independently") {
    const StickResult res = xello::hid::ApplyStickDeadzone(
        0.10f, 1.0f, xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kAxial);
    REQUIRE(res.x == 0);
    REQUIRE(res.y == xello::hid::xinput_thumb_max);

    const StickResult neg = xello::hid::ApplyStickDeadzone(
        -0.50f, -0.10f, xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kAxial);
    REQUIRE(neg.x < 0);
    REQUIRE(neg.y == 0);
  }

  SECTION("DeadzoneMode::kNone and non-finite sanitization") {
    const StickResult raw = xello::hid::ApplyStickDeadzone(0.5f, -0.5f, 7849, DeadzoneMode::kNone);
    REQUIRE(raw.x == 16384);
    REQUIRE(raw.y == -16384);

    const StickResult nan_res = xello::hid::ApplyStickDeadzone(
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
        xello::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(nan_res.x == 0);
    REQUIRE(nan_res.y == 0);
  }

  SECTION("Trigger normalization defaults to 0 raw passthrough and honors explicit threshold 30") {
    REQUIRE(xello::hid::NormalizeTrigger(0.0f) == 0U);
    REQUIRE(xello::hid::NormalizeTrigger(30.0f / 255.0f) == 30U);
    REQUIRE(xello::hid::NormalizeTrigger(0.5f) == 128U);
    REQUIRE(xello::hid::NormalizeTrigger(30.0f / 255.0f, xello::hid::xinput_trigger_threshold) ==
            0U);
    REQUIRE(xello::hid::NormalizeTrigger(31.0f / 255.0f, xello::hid::xinput_trigger_threshold) >=
            1U);
    REQUIRE(xello::hid::NormalizeTrigger(0.5f, xello::hid::xinput_trigger_threshold) > 100U);
    REQUIRE(xello::hid::NormalizeTrigger(1.0f) == 255U);
    REQUIRE(xello::hid::NormalizeTrigger(1.5f) == 255U);
    REQUIRE(xello::hid::NormalizeTrigger(-0.2f) == 0U);
    REQUIRE(xello::hid::NormalizeTrigger(std::numeric_limits<float>::quiet_NaN()) == 0U);
    REQUIRE(xello::hid::NormalizeTrigger(0.5f, 0U) == 128U);
    REQUIRE(xello::hid::NormalizeTrigger(1.0f, 255U) == 0U);
  }
}

TEST_CASE("HID button mapping supports Xbox, DualSense, Switch Pro, Elite paddles, and CVars",
          "[hid][mapping]") {
  SECTION("ControllerKindName covers every kind") {
    REQUIRE(ControllerKindName(ControllerKind::kUnknown) == "Unknown");
    REQUIRE(ControllerKindName(ControllerKind::kXbox) == "Xbox");
    REQUIRE(ControllerKindName(ControllerKind::kDualSense) == "DualSense");
    REQUIRE(ControllerKindName(ControllerKind::kDualShock4) == "DualShock 4");
    REQUIRE(ControllerKindName(ControllerKind::kSwitchPro) == "Switch Pro");
    REQUIRE(ControllerKindName(ControllerKind::kMFi) == "MFi");
    REQUIRE(ControllerKindName(ControllerKind::kKeyboard) == "Keyboard");
  }

  SECTION("Switch Pro positional remapping transposes A<->B and X<->Y when enabled") {
    GamepadMappingConfig cfg{};
    cfg.nintendo_positional_layout = true;

    const std::uint16_t a_out = xello::hid::RemapButtonsForControllerKind(
        xello::hid::xinput_button_a | xello::hid::xinput_button_start, ControllerKind::kSwitchPro,
        cfg);
    REQUIRE(a_out == (xello::hid::xinput_button_b | xello::hid::xinput_button_start));

    const std::uint16_t bxy_out = xello::hid::RemapButtonsForControllerKind(
        xello::hid::xinput_button_b | xello::hid::xinput_button_x, ControllerKind::kSwitchPro, cfg);
    REQUIRE(bxy_out == (xello::hid::xinput_button_a | xello::hid::xinput_button_y));

    const std::uint16_t y_out = xello::hid::RemapButtonsForControllerKind(
        xello::hid::xinput_button_y, ControllerKind::kSwitchPro, cfg);
    REQUIRE(y_out == xello::hid::xinput_button_x);

    cfg.nintendo_positional_layout = false;
    REQUIRE(xello::hid::RemapButtonsForControllerKind(xello::hid::xinput_button_a,
                                                      ControllerKind::kSwitchPro,
                                                      cfg) == xello::hid::xinput_button_a);
  }

  SECTION("Xbox Elite paddles, DualSense touchpad, and Guide forwarding policy") {
    GamepadMappingConfig cfg{};
    cfg.elite_paddle_bindings = {xello::hid::xinput_button_a, xello::hid::xinput_button_b,
                                 xello::hid::xinput_button_x, xello::hid::xinput_button_y};

    RawGamepadSample xbox{};
    xbox.kind = ControllerKind::kXbox;
    xbox.elite_paddles = 0x05U;  // Paddles 1 and 3.
    xbox.guide_pressed = true;
    xbox.buttons = xello::hid::xinput_button_guide;
    xbox.left_trigger = 1.0f;
    xbox.right_stick_x = 1.0f;

    // Default forward_guide_button_to_guest = false masks Guide out of guest buttons.
    const XInputGamepad gp_no_guide = xello::hid::ConvertRawSampleToXInputGamepad(xbox, cfg);
    REQUIRE(gp_no_guide.buttons == (xello::hid::xinput_button_a | xello::hid::xinput_button_x));
    REQUIRE(gp_no_guide.left_trigger == 255U);
    REQUIRE(gp_no_guide.thumb_rx == xello::hid::xinput_thumb_max);

    cfg.forward_guide_button_to_guest = true;
    const XInputGamepad gp_with_guide = xello::hid::ConvertRawSampleToXInputGamepad(xbox, cfg);
    REQUIRE((gp_with_guide.buttons & xello::hid::xinput_button_guide) != 0U);

    RawGamepadSample ds{};
    ds.kind = ControllerKind::kDualSense;
    ds.touchpad_pressed = true;
    const XInputGamepad ds_gp = xello::hid::ConvertRawSampleToXInputGamepad(ds, cfg);
    REQUIRE((ds_gp.buttons & xello::hid::xinput_button_back) != 0U);
  }

  SECTION("CVar overrides update GamepadMappingConfig and RumbleMappingConfig") {
    xello::hid::EnsureHidCVarsRegistered();
    auto& cvars = xello::base::CVarRegistry::Instance();

    const auto orig_left = cvars.Get<std::int64_t>("hid.left_deadzone").value_or(0);
    const auto orig_right = cvars.Get<std::int64_t>("hid.right_deadzone").value_or(0);
    const auto orig_trig = cvars.Get<std::int64_t>("hid.trigger_threshold").value_or(0);
    const auto orig_nintendo = cvars.Get<bool>("hid.nintendo_positional_layout").value_or(true);
    const auto orig_rumble = cvars.Get<bool>("hid.rumble").value_or(true);
    const auto orig_impulse = cvars.Get<bool>("hid.impulse_triggers").value_or(false);

    // Default host deadzones & trigger threshold MUST be 0 (1:1 raw Xbox 360 hardware parity).
    const GamepadMappingConfig default_cfg{};
    CHECK(default_cfg.left_deadzone == 0);
    CHECK(default_cfg.right_deadzone == 0);
    CHECK(default_cfg.trigger_threshold == 0U);
    CHECK(orig_left == 0);
    CHECK(orig_right == 0);
    CHECK(orig_trig == 0);

    REQUIRE(cvars.Set<std::int64_t>("hid.left_deadzone", 4000));
    REQUIRE(cvars.Set<std::int64_t>("hid.right_deadzone", 5000));
    REQUIRE(cvars.Set<std::int64_t>("hid.trigger_threshold", 20));
    REQUIRE(cvars.Set<bool>("hid.nintendo_positional_layout", false));
    REQUIRE(cvars.Set<bool>("hid.rumble", false));
    REQUIRE(cvars.Set<bool>("hid.impulse_triggers", true));

    const GamepadMappingConfig map_cfg = GamepadMappingConfig::FromCVars();
    REQUIRE(map_cfg.left_deadzone == 4000);
    REQUIRE(map_cfg.right_deadzone == 5000);
    REQUIRE(map_cfg.trigger_threshold == 20U);
    REQUIRE_FALSE(map_cfg.nintendo_positional_layout);

    const RumbleMappingConfig rumble_cfg = RumbleMappingConfig::FromCVars();
    REQUIRE_FALSE(rumble_cfg.enabled);
    REQUIRE(rumble_cfg.synthesize_impulse_triggers);

    // Restore original CVar values so other tests remain isolated.
    (void)cvars.Set<std::int64_t>("hid.left_deadzone", orig_left);
    (void)cvars.Set<std::int64_t>("hid.right_deadzone", orig_right);
    (void)cvars.Set<std::int64_t>("hid.trigger_threshold", orig_trig);
    (void)cvars.Set<bool>("hid.nintendo_positional_layout", orig_nintendo);
    (void)cvars.Set<bool>("hid.rumble", orig_rumble);
    (void)cvars.Set<bool>("hid.impulse_triggers", orig_impulse);
  }

  SECTION("XInputButtonBitToVirtualKey covers all standard buttons") {
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_a) ==
            xello::hid::xinput_vk_pad_a);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_b) ==
            xello::hid::xinput_vk_pad_b);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_x) ==
            xello::hid::xinput_vk_pad_x);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_y) ==
            xello::hid::xinput_vk_pad_y);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_left_shoulder) ==
            xello::hid::xinput_vk_pad_lshoulder);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_right_shoulder) ==
            xello::hid::xinput_vk_pad_rshoulder);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_dpad_up) ==
            xello::hid::xinput_vk_pad_dpad_up);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_dpad_down) ==
            xello::hid::xinput_vk_pad_dpad_down);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_dpad_left) ==
            xello::hid::xinput_vk_pad_dpad_left);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_dpad_right) ==
            xello::hid::xinput_vk_pad_dpad_right);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_start) ==
            xello::hid::xinput_vk_pad_start);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_back) ==
            xello::hid::xinput_vk_pad_back);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_left_thumb) ==
            xello::hid::xinput_vk_pad_lthumb_press);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_right_thumb) ==
            xello::hid::xinput_vk_pad_rthumb_press);
    REQUIRE(xello::hid::XInputButtonBitToVirtualKey(xello::hid::xinput_button_guide) == 0U);
  }
}

TEST_CASE("HID dual-motor rumble math and CoreHaptics continuous pattern validation",
          "[hid][rumble]") {
  const HapticRumbleCommand silent = xello::hid::MapXInputVibrationToHaptics(XInputVibration{});
  REQUIRE_FALSE(silent.active);
  REQUIRE(silent.left_heavy_intensity == 0.0f);
  REQUIRE(silent.right_light_intensity == 0.0f);
  REQUIRE(silent.left_sharpness == Catch::Approx(0.15f));
  REQUIRE(silent.right_sharpness == Catch::Approx(0.85f));

  const HapticRumbleCommand full = xello::hid::MapXInputVibrationToHaptics(
      XInputVibration{.left_motor_speed = 65535U, .right_motor_speed = 32768U});
  REQUIRE(full.active);
  REQUIRE(full.left_heavy_intensity == Catch::Approx(1.0f));
  REQUIRE(full.right_light_intensity == Catch::Approx(0.5f).margin(0.001f));
  REQUIRE(full.left_trigger_intensity == 0.0f);
  REQUIRE(full.right_trigger_intensity == 0.0f);

  RumbleMappingConfig trigger_cfg{};
  trigger_cfg.master_gain = 0.8f;
  trigger_cfg.synthesize_impulse_triggers = true;
  trigger_cfg.impulse_trigger_scale = 0.5f;
  const HapticRumbleCommand with_triggers = xello::hid::MapXInputVibrationToHaptics(
      XInputVibration{.left_motor_speed = 65535U, .right_motor_speed = 65535U}, trigger_cfg);
  REQUIRE(with_triggers.left_heavy_intensity == Catch::Approx(0.8f));
  REQUIRE(with_triggers.right_light_intensity == Catch::Approx(0.8f));
  REQUIRE(with_triggers.left_trigger_intensity == Catch::Approx(0.4f));
  REQUIRE(with_triggers.right_trigger_intensity == Catch::Approx(0.4f));

  RumbleMappingConfig disabled_cfg{};
  disabled_cfg.enabled = false;
  const HapticRumbleCommand muted = xello::hid::MapXInputVibrationToHaptics(
      XInputVibration{.left_motor_speed = 65535U, .right_motor_speed = 65535U}, disabled_cfg);
  REQUIRE_FALSE(muted.active);
  REQUIRE(muted.left_heavy_intensity == 0.0f);
  REQUIRE(muted.right_light_intensity == 0.0f);

  // Live CoreHaptics CHHapticPattern + CHHapticDynamicParameter construction check.
  REQUIRE(GCInputDriver::ValidateCoreHapticsPatternForTesting(0.15f, 0.75f, 0.15f));
  REQUIRE(GCInputDriver::ValidateCoreHapticsPatternForTesting(0.85f, 0.40f, 0.90f));

  // Continuous-player HapticMotorStateMachine lifecycle (lazy wake, zero-restart modulation,
  // resetHandler/stoppedHandler recovery, and permanent disconnect).
  HapticMotorStateMachine fsm(0.15f);
  REQUIRE(fsm.base_sharpness() == Catch::Approx(0.15f));
  REQUIRE_FALSE(fsm.is_engine_running());
  REQUIRE_FALSE(fsm.is_player_started());

  // Zero intensity on idle engine does not wake hardware.
  const HapticMotorAction idle = fsm.PlanUpdate(0.0f, 0.15f, true);
  REQUIRE_FALSE(idle.should_send_params);
  REQUIRE_FALSE(idle.should_start_engine);

  // First non-zero rumble wakes engine, starts player, and sends dynamic parameters.
  const HapticMotorAction first = fsm.PlanUpdate(0.75f, 0.25f, true);
  REQUIRE(first.should_start_engine);
  REQUIRE(first.should_start_player);
  REQUIRE_FALSE(first.should_rebuild_player);
  REQUIRE(first.should_send_params);
  REQUIRE(first.intensity == Catch::Approx(0.75f));
  REQUIRE(first.sharpness_delta == Catch::Approx(0.10f).margin(0.001f));
  fsm.MarkEngineStarted();
  fsm.MarkPlayerStarted();
  REQUIRE(fsm.is_engine_running());
  REQUIRE(fsm.is_player_started());

  // Subsequent updates (including silence 0.0) modulate dynamically with ZERO stop/restart.
  const HapticMotorAction smooth = fsm.PlanUpdate(0.30f, 0.15f, true);
  REQUIRE_FALSE(smooth.should_start_engine);
  REQUIRE_FALSE(smooth.should_start_player);
  REQUIRE_FALSE(smooth.should_rebuild_player);
  REQUIRE(smooth.should_send_params);

  const HapticMotorAction zero_while_active = fsm.PlanUpdate(0.0f, 0.15f, true);
  REQUIRE(zero_while_active.should_send_params);
  REQUIRE(zero_while_active.intensity == 0.0f);

  // Non-permanent engine stop (e.g., background interruption) restarts cleanly on next rumble.
  fsm.OnEngineStopped(false);
  REQUIRE_FALSE(fsm.is_engine_running());
  REQUIRE_FALSE(fsm.is_player_started());
  REQUIRE_FALSE(fsm.is_disconnected());
  const HapticMotorAction recover_stop = fsm.PlanUpdate(0.5f, 0.15f, true);
  REQUIRE(recover_stop.should_start_engine);
  REQUIRE(recover_stop.should_start_player);

  // CoreHaptics resetHandler forces player rebuild; MarkSendFailed does the same.
  fsm.OnEngineReset();
  REQUIRE(fsm.needs_rebuild());
  const HapticMotorAction recover_reset = fsm.PlanUpdate(0.6f, 0.15f, true);
  REQUIRE(recover_reset.should_rebuild_player);
  fsm.MarkPlayerReady();
  REQUIRE_FALSE(fsm.needs_rebuild());
  fsm.MarkSendFailed();
  REQUIRE(fsm.needs_rebuild());

  // Permanent disconnect silences all future updates until Reset.
  fsm.OnEngineStopped(true);
  REQUIRE(fsm.is_disconnected());
  REQUIRE_FALSE(fsm.PlanUpdate(1.0f, 0.15f, true).should_send_params);

  fsm.Reset(0.85f);
  REQUIRE_FALSE(fsm.is_disconnected());
  REQUIRE(fsm.base_sharpness() == Catch::Approx(0.85f));
}

TEST_CASE("AtomicGamepadSlot is tear-free and achieves sub-millisecond multi-threaded poll latency",
          "[hid][atomic][latency]") {
  AtomicGamepadSlot slot;
  REQUIRE_FALSE(slot.IsConnected());
  REQUIRE(slot.Kind() == ControllerKind::kUnknown);

  XInputGamepad gp{};
  gp.buttons = xello::hid::xinput_button_a;
  gp.thumb_lx = 12345;
  REQUIRE(slot.Publish(gp, true, false, ControllerKind::kXbox, 1000U));
  REQUIRE(slot.IsConnected());
  REQUIRE(slot.Kind() == ControllerKind::kXbox);

  // Publishing identical state does not increment packet_number.
  REQUIRE_FALSE(slot.Publish(gp, true, false, ControllerKind::kXbox, 2000U));
  const GamepadSlotSnapshot s1 = slot.ReadSnapshot();
  REQUIRE(s1.connected);
  REQUIRE(s1.state.packet_number == 1U);
  REQUIRE(s1.state.gamepad == gp);
  REQUIRE(s1.timestamp_ns == 2000U);

  slot.PublishDisconnected(3000U);
  const GamepadSlotSnapshot s2 = slot.ReadSnapshot();
  REQUIRE_FALSE(s2.connected);
  REQUIRE(s2.state.packet_number == 2U);
  REQUIRE(s2.state.gamepad == XInputGamepad{});

  slot.Reset();
  REQUIRE(slot.ReadSnapshot().state.packet_number == 0U);

  // Multi-threaded producer/consumer coherency & poll-latency stress test.
  constexpr std::uint32_t producer_iterations = 40'000U;
  constexpr std::uint32_t consumer_polls = 50'000U;
  std::atomic<bool> start_flag{false};
  std::atomic<bool> producer_done{false};
  std::atomic<std::uint64_t> torn_reads{0U};

  // Seed initial coherent state (pattern = 1).
  auto make_coherent_gamepad = [](std::uint32_t seq) noexcept -> XInputGamepad {
    const auto lo16 = static_cast<std::uint16_t>(seq & 0xFFFFU);
    XInputGamepad out{};
    out.buttons = lo16;
    out.left_trigger = static_cast<std::uint8_t>(seq & 0xFFU);
    out.right_trigger = static_cast<std::uint8_t>((~seq) & 0xFFU);
    out.thumb_lx = static_cast<std::int16_t>(lo16);
    out.thumb_ly = static_cast<std::int16_t>(~lo16);
    out.thumb_rx = static_cast<std::int16_t>(lo16 ^ 0x5A5AU);
    out.thumb_ry = static_cast<std::int16_t>(lo16 ^ 0xA5A5U);
    return out;
  };

  (void)slot.Publish(make_coherent_gamepad(1U), true, false, ControllerKind::kXbox,
                     xello::base::QueryHostUptimeNs());

  std::thread producer([&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t seq = 2U; seq <= producer_iterations; ++seq) {
      (void)slot.Publish(make_coherent_gamepad(seq), true, (seq & 1U) != 0U, ControllerKind::kXbox,
                         xello::base::QueryHostUptimeNs());
    }
    producer_done.store(true, std::memory_order_release);
  });

  start_flag.store(true, std::memory_order_release);

  std::uint64_t total_poll_ns = 0U;
  std::uint64_t max_poll_ns = 0U;
  std::uint32_t last_packet = 0U;

  for (std::uint32_t i = 0U; i < consumer_polls; ++i) {
    const std::uint64_t t0 = xello::base::QueryHostUptimeNs();
    const GamepadSlotSnapshot snap = slot.ReadSnapshot();
    const std::uint64_t t1 = xello::base::QueryHostUptimeNs();
    const std::uint64_t dt = (t1 >= t0) ? (t1 - t0) : 0U;
    total_poll_ns += dt;
    if (dt > max_poll_ns) {
      max_poll_ns = dt;
    }

    // Verify monotonic packet numbers and zero field tearing.
    if (snap.state.packet_number < last_packet || !snap.connected) {
      torn_reads.fetch_add(1U, std::memory_order_relaxed);
    }
    last_packet = snap.state.packet_number;

    const std::uint32_t b = snap.state.gamepad.buttons;
    const bool coherent =
        (snap.state.gamepad.left_trigger == static_cast<std::uint8_t>(b & 0xFFU)) &&
        (snap.state.gamepad.right_trigger == static_cast<std::uint8_t>((~b) & 0xFFU)) &&
        (snap.state.gamepad.thumb_lx == static_cast<std::int16_t>(b)) &&
        (snap.state.gamepad.thumb_ly == static_cast<std::int16_t>(~b)) &&
        (snap.state.gamepad.thumb_rx == static_cast<std::int16_t>(b ^ 0x5A5AU)) &&
        (snap.state.gamepad.thumb_ry == static_cast<std::int16_t>(b ^ 0xA5A5U));
    if (!coherent) {
      torn_reads.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  producer.join();

  const double avg_poll_us =
      static_cast<double>(total_poll_ns) / (static_cast<double>(consumer_polls) * 1000.0);
  const double max_poll_ms = static_cast<double>(max_poll_ns) / 1'000'000.0;
  INFO("AtomicGamepadSlot avg_poll_us=" << avg_poll_us << " max_poll_ms=" << max_poll_ms);

  REQUIRE(torn_reads.load() == 0U);
  REQUIRE(avg_poll_us < 100.0);  // Sub-100us average (typically < 0.2us), far under 4000us KPI.
  REQUIRE(max_poll_ms < 4.0);
}

TEST_CASE("KeyboardDriver maps keys to XInput state, diagonal sticks, keystrokes, and Guide",
          "[hid][keyboard]") {
  KeyboardDriver driver;
  REQUIRE(driver.Initialize());
  REQUIRE(driver.Initialize());  // Idempotent.
  REQUIRE(driver.IsInitialized());
  REQUIRE(driver.IsEnabled());

  std::vector<std::pair<std::uint32_t, bool>> guide_events;
  driver.SetGuideButtonCallback([&](std::uint32_t user_index, bool pressed) {
    guide_events.emplace_back(user_index, pressed);
  });

  std::vector<XInputKeystroke> emitted_keystrokes;
  driver.SetKeystrokeCallback([&](const XInputKeystroke& ks) { emitted_keystrokes.push_back(ks); });

  SECTION("WASD left stick, diagonal normalization, and opposing-axis cancellation") {
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_w, true));
    REQUIRE_FALSE(driver.SetKeyState(xello::hid::mac_vk_w, true));  // No-op repeat.
    REQUIRE(driver.IsKeyPressed(xello::hid::mac_vk_w));

    XInputState st{};
    std::uint64_t ts = 0U;
    REQUIRE(driver.GetState(&st, &ts) == InputResult::kSuccess);
    REQUIRE(ts > 0U);
    REQUIRE(st.gamepad.thumb_lx == 0);
    REQUIRE(st.gamepad.thumb_ly == xello::hid::xinput_thumb_max);

    // Diagonal W + D -> normalized to unit circle (~23170, ~23170).
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_d, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_lx == Catch::Approx(23170).margin(2));
    REQUIRE(st.gamepad.thumb_ly == Catch::Approx(23170).margin(2));

    // Pressing S cancels W -> Y returns to 0 while D remains +max.
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_s, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_lx == xello::hid::xinput_thumb_max);
    REQUIRE(st.gamepad.thumb_ly == 0);

    // IJKL right stick + A left stick + all D-Pad arrows.
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_a, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_d, false));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_j, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_k, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_lx == xello::hid::xinput_thumb_min);
    REQUIRE(st.gamepad.thumb_rx < -20000);
    REQUIRE(st.gamepad.thumb_ry < -20000);

    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_j, false));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_k, false));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_l, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_i, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_down_arrow, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_left_arrow, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_rx > 20000);
    REQUIRE(st.gamepad.thumb_ry > 20000);
    REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_dpad_down) != 0U);
    REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_dpad_left) != 0U);
  }

  SECTION("Face buttons, alt bindings, arrows, shoulders, triggers, start/back, and Guide") {
    // Space and Z both bind to A; releasing Space while Z held preserves A.
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_space, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_z, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_space, false));

    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_x, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_c, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_v, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_q, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_e, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_1, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_3, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_return, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_tab, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_up_arrow, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_right_arrow, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_left_control, true));
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_r, true));

    XInputState st{};
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    const auto expected_buttons = static_cast<std::uint16_t>(
        static_cast<std::uint32_t>(xello::hid::xinput_button_a) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_b) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_x) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_y) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_left_shoulder) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_right_shoulder) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_start) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_back) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_up) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_right) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_left_thumb) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_right_thumb));
    REQUIRE(st.gamepad.buttons == expected_buttons);
    REQUIRE(st.gamepad.left_trigger == 255U);
    REQUIRE(st.gamepad.right_trigger == 255U);
    REQUIRE_FALSE(emitted_keystrokes.empty());

    // Escape triggers Guide callback edge (press + release).
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_escape, true));
    REQUIRE(driver.IsGuidePressed());
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_escape, false));
    REQUIRE_FALSE(driver.IsGuidePressed());
    REQUIRE(guide_events.size() == 2U);
    REQUIRE(guide_events[0U] == std::pair<std::uint32_t, bool>{0U, true});
    REQUIRE(guide_events[1U] == std::pair<std::uint32_t, bool>{0U, false});

    // ResetAllKeys releases everything cleanly.
    driver.ResetAllKeys();
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad == XInputGamepad{});
  }

  SECTION("GCKeyCode translation, custom bindings, enable toggle, and boundary checks") {
    // USB HID Keyboard usage codes matching GCKeyCodes.h: W=26, Space=44, Escape=41.
    REQUIRE(driver.HandleGCKeyCode(44, true));  // GCKeyCodeSpacebar -> A.
    XInputState st{};
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_a) != 0U);
    REQUIRE(driver.HandleGCKeyCode(44, false));
    REQUIRE_FALSE(driver.HandleGCKeyCode(99999, true));

    // Null NSEvent and out-of-range keycode safely ignored.
    REQUIRE_FALSE(driver.HandleAppKitKeyEvent(nullptr));
    REQUIRE_FALSE(driver.SetKeyState(300U, true));
    REQUIRE_FALSE(driver.IsKeyPressed(300U));
    REQUIRE(driver.GetState(nullptr) == InputResult::kInvalidParameter);

    // Real AppKit NSEvent keyDown, keyUp, and flagsChanged routing.
    REQUIRE(driver.DispatchSyntheticAppKitKeyEventForTesting(xello::hid::mac_vk_c, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_x) != 0U);
    REQUIRE(driver.DispatchSyntheticAppKitKeyEventForTesting(xello::hid::mac_vk_c, false));

    REQUIRE(driver.DispatchSyntheticAppKitFlagsEventForTesting(true, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.left_trigger == 255U);
    REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_left_thumb) != 0U);
    REQUIRE(driver.DispatchSyntheticAppKitFlagsEventForTesting(false, false));

    // GCKeyboard / AppKit monitor lifecycle init & teardown.
    KeyboardDriverConfig mon_cfg{};
    mon_cfg.install_appkit_monitor = true;
    mon_cfg.enable_gc_keyboard = true;
    KeyboardDriver mon_driver(mon_cfg);
    REQUIRE(mon_driver.Initialize());
    mon_driver.Shutdown();

    // Custom binding and SampleCurrentState.
    KeyboardBindings custom = driver.GetBindings();
    custom.button_y = xello::hid::mac_vk_2;
    driver.SetBindings(custom);
    REQUIRE(driver.GetBindings().button_y == xello::hid::mac_vk_2);
    REQUIRE(driver.SetKeyState(xello::hid::mac_vk_2, true));
    REQUIRE((driver.SampleCurrentState().buttons & xello::hid::xinput_button_y) != 0U);

    GamepadMappingConfig map_cfg = driver.GetMappingConfig();
    map_cfg.forward_guide_button_to_guest = true;
    driver.SetMappingConfig(map_cfg);
    REQUIRE(driver.GetMappingConfig().forward_guide_button_to_guest);

    driver.SetEnabled(false);
    REQUIRE_FALSE(driver.IsEnabled());
    REQUIRE(driver.GetState(&st) == InputResult::kDeviceNotConnected);
    driver.SetEnabled(true);
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
  }

  driver.Shutdown();
  REQUIRE_FALSE(driver.IsInitialized());
  XInputState after_shutdown{};
  REQUIRE(driver.GetState(&after_shutdown) == InputResult::kDeviceNotConnected);
}

TEST_CASE("GCInputDriver initializes live on macOS 27 and handles Guide settings and snapshots",
          "[hid][gamecontroller]") {
  GCDriverConfig cfg{};
  cfg.monitor_background_events = false;
  cfg.enable_haptics = true;
  cfg.enable_guide_button_capture = true;

  GCInputDriver driver(cfg);
  // Querying Guide settings before Initialize() exercises lazy manager fallback cleanly.
  REQUIRE_FALSE(GuideButtonActionName(driver.QueryGuideButtonSetting()).empty());
  REQUIRE(driver.QueryGuideButtonSettingDetailed().action == driver.QueryGuideButtonSetting());

  REQUIRE(driver.Initialize());
  REQUIRE(driver.Initialize());  // Idempotent.
  REQUIRE(driver.IsInitialized());

  SECTION("Live macOS 27 GCControllerHomeButtonSettingsManager query and enum mapping") {
    const GuideButtonAction action = driver.QueryGuideButtonSetting();
    REQUIRE_FALSE(GuideButtonActionName(action).empty());

    const auto detailed = driver.QueryGuideButtonSettingDetailed();
    REQUIRE(detailed.action == action);

    // Verify exact SDK raw enum value mapping across all 4 Home action & battery states.
    REQUIRE(GCInputDriver::MapRawInAppHomeAction(-1) == GuideButtonAction::kUnknown);
    REQUIRE(GCInputDriver::MapRawInAppHomeAction(0) == GuideButtonAction::kSystemDefault);
    REQUIRE(GCInputDriver::MapRawInAppHomeAction(1) == GuideButtonAction::kDeferToApp);
    REQUIRE(GCInputDriver::MapRawInAppHomeAction(std::numeric_limits<std::int64_t>::max()) ==
            GuideButtonAction::kDisabled);

    REQUIRE(GCInputDriver::MapRawBatteryState(-1) == BatteryState::kUnknown);
    REQUIRE(GCInputDriver::MapRawBatteryState(0) == BatteryState::kDischarging);
    REQUIRE(GCInputDriver::MapRawBatteryState(1) == BatteryState::kCharging);
    REQUIRE(GCInputDriver::MapRawBatteryState(2) == BatteryState::kFull);

    // Adaptive trigger bounds clamping.
    AdaptiveTriggerConfig raw_at{};
    raw_at.mode = AdaptiveTriggerMode::kSlopeFeedback;
    raw_at.start_position = 0.8f;
    raw_at.end_position = 0.2f;  // Inverted -> clamped above start_position.
    raw_at.start_strength = 1.5f;
    raw_at.end_strength = -0.3f;
    raw_at.frequency = std::numeric_limits<float>::quiet_NaN();
    const AdaptiveTriggerConfig clean_at = GCInputDriver::SanitizeAdaptiveTriggerConfig(raw_at);
    REQUIRE(clean_at.start_position == Catch::Approx(0.8f));
    REQUIRE(clean_at.end_position > clean_at.start_position);
    REQUIRE(clean_at.start_strength == Catch::Approx(1.0f));
    REQUIRE(clean_at.end_strength == Catch::Approx(0.0f));
    REQUIRE(clean_at.frequency == Catch::Approx(0.0f));

    REQUIRE(GuideButtonActionName(GuideButtonAction::kUnknown) == "unknown");
    REQUIRE(GuideButtonActionName(GuideButtonAction::kSystemDefault) == "system_default");
    REQUIRE(GuideButtonActionName(GuideButtonAction::kDeferToApp) == "defer_to_app");
    REQUIRE(GuideButtonActionName(GuideButtonAction::kDisabled) == "disabled");
  }

  SECTION("Controller classification covers Xbox, DualSense, DualShock 4, Switch Pro, and MFi") {
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(true, false, false, true, "", "") ==
            ControllerKind::kXbox);
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(false, true, false, true, "", "") ==
            ControllerKind::kDualSense);
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(false, false, true, true, "", "") ==
            ControllerKind::kDualShock4);
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(false, false, false, true,
                                                      "Nintendo Switch Pro Controller",
                                                      "") == ControllerKind::kSwitchPro);
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(
                false, false, false, true, "HID", "Pro Controller") == ControllerKind::kSwitchPro);
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(false, false, false, true, "MFi", "") ==
            ControllerKind::kMFi);
    REQUIRE(GCInputDriver::ClassifyControllerMetadata(false, false, false, false, "", "") ==
            ControllerKind::kUnknown);
  }

  SECTION("Safe validation with disconnected slots and invalid parameters") {
    XInputState st{};
    XInputCapabilities caps{};
    REQUIRE(driver.GetState(0U, nullptr) == InputResult::kInvalidParameter);
    REQUIRE(driver.GetState(xello::hid::max_input_users, &st) == InputResult::kDeviceNotConnected);
    REQUIRE(driver.GetCapabilities(0U, 0U, nullptr) == InputResult::kInvalidParameter);
    REQUIRE(driver.GetCapabilities(0U, 0x8000U, &caps) == InputResult::kInvalidParameter);
    REQUIRE(driver.GetCapabilities(xello::hid::max_input_users, 0U, &caps) ==
            InputResult::kDeviceNotConnected);
    REQUIRE(driver.SetVibration(xello::hid::max_input_users, XInputVibration{1000U, 2000U}) ==
            InputResult::kDeviceNotConnected);
    REQUIRE(driver.SetImpulseTriggerVibration(xello::hid::max_input_users, 0.5f, 0.5f) ==
            InputResult::kDeviceNotConnected);
    REQUIRE(driver.SetDualSenseAdaptiveTrigger(xello::hid::max_input_users, false,
                                               AdaptiveTriggerConfig{}) ==
            InputResult::kDeviceNotConnected);
    if (!driver.IsControllerConnected(3U)) {
      REQUIRE(driver.GetState(3U, &st) == InputResult::kDeviceNotConnected);
      REQUIRE(driver.GetCapabilities(3U, 0U, &caps) == InputResult::kDeviceNotConnected);
      REQUIRE(driver.SetVibration(3U, XInputVibration{100U, 200U}) ==
              InputResult::kDeviceNotConnected);
      REQUIRE(driver.SetImpulseTriggerVibration(3U, 0.5f, 0.5f) ==
              InputResult::kDeviceNotConnected);
      REQUIRE(driver.SetDualSenseAdaptiveTrigger(3U, false, AdaptiveTriggerConfig{}) ==
              InputResult::kDeviceNotConnected);
      REQUIRE_FALSE(driver.UpdateSyntheticSnapshotForTesting(3U, RawGamepadSample{}));
      REQUIRE_FALSE(driver.AttachSyntheticHapticsForTesting(3U, true, true));
      REQUIRE_FALSE(driver.TriggerSyntheticHapticsResetForTesting(3U, false));
      driver.TriggerGuideButtonForTesting(3U, true);
    }
    REQUIRE_FALSE(driver.AttachSyntheticHapticsForTesting(9U, true, true));
    REQUIRE_FALSE(driver.TriggerSyntheticHapticsResetForTesting(9U, false));
    REQUIRE(driver.QuerySyntheticHapticsMetricsForTesting(9U).dynamic_updates == 0U);
    driver.TriggerGuideButtonForTesting(9U, true);
    REQUIRE(driver.GetLastVibration(xello::hid::max_input_users) == XInputVibration{});
    REQUIRE_FALSE(driver.IsControllerConnected(xello::hid::max_input_users));
    REQUIRE_FALSE(driver.GetControllerInfo(xello::hid::max_input_users).connected);
  }

  SECTION("End-to-end GameController snapshot attach, poll, capabilities, rumble, Guide & detach") {
    std::vector<std::pair<std::uint32_t, bool>> conn_events;
    driver.SetConnectionCallback(
        [&](std::uint32_t idx, bool connected, const ConnectedControllerInfo& /*info*/) {
          conn_events.emplace_back(idx, connected);
        });

    std::vector<std::pair<std::uint32_t, bool>> guide_events;
    driver.SetGuideButtonCallback(
        [&](std::uint32_t idx, bool pressed) { guide_events.emplace_back(idx, pressed); });
    driver.SetGuideSettingsChangedCallback([](GuideButtonAction /*action*/) {});

    const std::int32_t slot = driver.AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(slot >= 0);
    const auto u_slot = static_cast<std::uint32_t>(slot);
    REQUIRE(driver.IsControllerConnected(u_slot));
    REQUIRE(driver.ConnectedCount() >= 1U);

    const ConnectedControllerInfo info = driver.GetControllerInfo(u_slot);
    REQUIRE(info.connected);
    REQUIRE(info.user_index == u_slot);
    const auto all_info = driver.GetAllControllerInfo();
    REQUIRE(all_info[u_slot].connected);

    RawGamepadSample sample{};
    sample.kind = ControllerKind::kXbox;
    sample.buttons = static_cast<std::uint16_t>(
        static_cast<std::uint32_t>(xello::hid::xinput_button_a) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_right_shoulder) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_up) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_right) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_start));
    sample.left_stick_x = 1.0f;
    sample.left_stick_y = 0.0f;
    sample.right_stick_x = 0.0f;
    sample.right_stick_y = -1.0f;
    sample.left_trigger = 0.5f;
    sample.right_trigger = 1.0f;
    REQUIRE(driver.UpdateSyntheticSnapshotForTesting(u_slot, sample));

    XInputState polled{};
    std::uint64_t ts = 0U;
    REQUIRE(driver.GetState(u_slot, &polled, &ts) == InputResult::kSuccess);
    REQUIRE(ts > 0U);
    REQUIRE(polled.gamepad.buttons == sample.buttons);
    REQUIRE(polled.gamepad.thumb_lx == xello::hid::xinput_thumb_max);
    REQUIRE(polled.gamepad.thumb_ry == xello::hid::xinput_thumb_min);
    REQUIRE(polled.gamepad.left_trigger > 100U);
    REQUIRE(polled.gamepad.right_trigger == 255U);

    // Second snapshot pass exercising all remaining buttons (B, X, Y, LB, Back, L3, R3, D-Pad
    // Down/Left, Guide).
    RawGamepadSample sample2{};
    sample2.kind = ControllerKind::kXbox;
    sample2.buttons = static_cast<std::uint16_t>(
        static_cast<std::uint32_t>(xello::hid::xinput_button_b) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_x) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_y) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_left_shoulder) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_back) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_left_thumb) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_right_thumb) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_down) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_left));
    sample2.guide_pressed = true;
    REQUIRE(driver.UpdateSyntheticSnapshotForTesting(u_slot, sample2));
    REQUIRE(driver.GetState(u_slot, &polled) == InputResult::kSuccess);
    REQUIRE((polled.gamepad.buttons & xello::hid::xinput_button_b) != 0U);
    REQUIRE((polled.gamepad.buttons & xello::hid::xinput_button_dpad_down) != 0U);
    sample2.guide_pressed = false;
    REQUIRE(driver.UpdateSyntheticSnapshotForTesting(u_slot, sample2));
    REQUIRE_FALSE(driver.UpdateSyntheticSnapshotForTesting(xello::hid::max_input_users, sample2));

    // Also exercise live NSNotificationCenter connect/disconnect + valueChangedHandler +
    // pressedChangedHandler + settingsDidChangeHandler lifecycle.
    REQUIRE(driver.ExerciseNotificationLifecycleForTesting());
    guide_events.clear();

    XInputCapabilities caps{};
    REQUIRE(driver.GetCapabilities(u_slot, xello::hid::xinput_flag_gamepad, &caps) ==
            InputResult::kSuccess);
    REQUIRE(caps.type == xello::hid::xinput_devtype_gamepad);
    REQUIRE(caps.gamepad.buttons == xello::hid::xinput_button_standard_mask);

    // Rumble dispatches cleanly even on controllers without haptics hardware.
    const XInputVibration vib{.left_motor_speed = 40000U, .right_motor_speed = 20000U};
    REQUIRE(driver.SetVibration(u_slot, vib) == InputResult::kSuccess);
    REQUIRE(driver.GetLastVibration(u_slot) == vib);

    driver.SetRumbleEnabled(false);
    REQUIRE_FALSE(driver.IsRumbleEnabled());
    driver.SetRumbleEnabled(true);
    REQUIRE(driver.IsRumbleEnabled());

    // Snapshot controller has no impulse/adaptive trigger hardware -> kNotSupported.
    REQUIRE(driver.SetImpulseTriggerVibration(u_slot, 0.5f, 0.5f) == InputResult::kNotSupported);
    REQUIRE(driver.SetDualSenseAdaptiveTrigger(u_slot, true, AdaptiveTriggerConfig{}) ==
            InputResult::kNotSupported);

    // Attach dual-handle + impulse-trigger synthetic haptics to verify async haptics_queue
    // dispatch, continuous CHHapticDynamicParameter updates without stop/restart stutter,
    // resetHandler recovery, and single-handle blending fallback.
    REQUIRE(driver.AttachSyntheticHapticsForTesting(u_slot, true, true));
    REQUIRE(driver.GetCapabilities(u_slot, xello::hid::xinput_flag_gamepad, &caps) ==
            InputResult::kSuccess);
    REQUIRE((caps.flags & xello::hid::xinput_caps_ffb_supported) != 0U);

    REQUIRE(driver.SetVibration(u_slot, XInputVibration{65535U, 32768U}) == InputResult::kSuccess);
    auto hmetrics = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
    REQUIRE(hmetrics.engine_starts == 2U);
    REQUIRE(hmetrics.player_starts == 2U);
    REQUIRE(hmetrics.dynamic_updates == 2U);
    REQUIRE(hmetrics.last_left_intensity == Catch::Approx(1.0f));
    REQUIRE(hmetrics.last_right_intensity == Catch::Approx(0.5f).margin(0.002f));

    // Second rumble call updates dynamically with ZERO engine/player restarts.
    REQUIRE(driver.SetVibration(u_slot, XInputVibration{16384U, 65535U}) == InputResult::kSuccess);
    hmetrics = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
    REQUIRE(hmetrics.engine_starts == 2U);
    REQUIRE(hmetrics.player_starts == 2U);
    REQUIRE(hmetrics.dynamic_updates == 4U);
    REQUIRE(hmetrics.last_right_intensity == Catch::Approx(1.0f));

    // Impulse trigger actuators update asynchronously; muted cleanly when rumble disabled.
    REQUIRE(driver.SetImpulseTriggerVibration(u_slot, 0.6f, 0.8f) == InputResult::kSuccess);
    hmetrics = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
    REQUIRE(hmetrics.last_left_trigger_intensity == Catch::Approx(0.6f));
    REQUIRE(hmetrics.last_right_trigger_intensity == Catch::Approx(0.8f));
    driver.SetRumbleEnabled(false);
    REQUIRE(driver.SetImpulseTriggerVibration(u_slot, 0.9f, 0.9f) == InputResult::kSuccess);
    driver.SetRumbleEnabled(true);

    // CoreHaptics resetHandler triggers clean player rebuild & engine restart on next rumble.
    const std::uint32_t rebuilds_before = hmetrics.player_rebuilds;
    REQUIRE(driver.TriggerSyntheticHapticsResetForTesting(u_slot, false));
    REQUIRE(driver.SetVibration(u_slot, XInputVibration{32768U, 0U}) == InputResult::kSuccess);
    hmetrics = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
    REQUIRE(hmetrics.player_rebuilds == rebuilds_before + 1U);

    // Permanent disconnect stop suppresses further updates cleanly.
    REQUIRE(driver.TriggerSyntheticHapticsResetForTesting(u_slot, true));
    REQUIRE(driver.SetVibration(u_slot, XInputVibration{65535U, 0U}) == InputResult::kSuccess);

    // Single-handle fallback blending (for MFi/single-actuator controllers).
    REQUIRE(driver.AttachSyntheticHapticsForTesting(u_slot, false, false));
    REQUIRE(driver.SetVibration(u_slot, XInputVibration{16384U, 65535U}) == InputResult::kSuccess);
    hmetrics = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
    REQUIRE(hmetrics.last_left_intensity == Catch::Approx(1.0f));
    REQUIRE(driver.SetVibration(u_slot, XInputVibration{49152U, 0U}) == InputResult::kSuccess);
    hmetrics = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
    REQUIRE(hmetrics.last_left_intensity == Catch::Approx(0.75f).margin(0.002f));

    // Guide button edge notification.
    driver.TriggerGuideButtonForTesting(u_slot, true);
    driver.TriggerGuideButtonForTesting(u_slot, false);
    REQUIRE(guide_events.size() == 2U);
    REQUIRE(guide_events[0U] == std::pair<std::uint32_t, bool>{u_slot, true});
    REQUIRE(guide_events[1U] == std::pair<std::uint32_t, bool>{u_slot, false});

    // Mapping & rumble config round-trip.
    GamepadMappingConfig mcfg = driver.GetMappingConfig();
    mcfg.left_deadzone = 6000;
    driver.SetMappingConfig(mcfg);
    REQUIRE(driver.GetMappingConfig().left_deadzone == 6000);

    RumbleMappingConfig rcfg = driver.GetRumbleConfig();
    rcfg.master_gain = 0.75f;
    driver.SetRumbleConfig(rcfg);
    REQUIRE(driver.GetRumbleConfig().master_gain == Catch::Approx(0.75f));

    // Fill remaining slots up to max_input_users (4) and verify 5th attach is rejected.
    std::vector<std::uint32_t> extra_slots;
    while (driver.ConnectedCount() < xello::hid::max_input_users) {
      const std::int32_t extra = driver.AttachSyntheticSnapshotControllerForTesting();
      REQUIRE(extra >= 0);
      extra_slots.push_back(static_cast<std::uint32_t>(extra));
    }
    REQUIRE(driver.AttachSyntheticSnapshotControllerForTesting() == -1);

    for (const std::uint32_t extra : extra_slots) {
      REQUIRE(driver.DetachSyntheticSnapshotControllerForTesting(extra));
    }
    REQUIRE(driver.DetachSyntheticSnapshotControllerForTesting(u_slot));
    REQUIRE_FALSE(driver.DetachSyntheticSnapshotControllerForTesting(u_slot));
    REQUIRE_FALSE(driver.IsControllerConnected(u_slot));
    REQUIRE(conn_events.size() >= 2U);
  }

  driver.Shutdown();
  REQUIRE_FALSE(driver.IsInitialized());
  XInputState after_shutdown{};
  REQUIRE(driver.GetState(0U, &after_shutdown) == InputResult::kDeviceNotConnected);
}

TEST_CASE("MacInputSystem integrates GameController, keyboard fallback, keystrokes, and telemetry",
          "[hid][mac_input]") {
  MacInputConfig cfg{};
  cfg.apply_cvar_overrides = true;
  cfg.keyboard_enabled = true;
  cfg.keyboard_config.install_appkit_monitor = false;
  cfg.keyboard_config.enable_gc_keyboard = false;

  MacInputSystem input(cfg);
  REQUIRE(input.BackendName() == "gamecontroller");
  REQUIRE(input.Initialize());
  REQUIRE(input.Initialize());  // Idempotent.
  REQUIRE(input.IsInitialized());

  const bool has_physical_slot0 = input.gc_driver().IsControllerConnected(0U);

  SECTION("Slot 0 keyboard fallback works seamlessly when no physical controller occupies slot 0") {
    if (!has_physical_slot0) {
      REQUIRE(input.IsKeyboardFallbackEnabled());
      REQUIRE(input.IsUserConnected(0U));
      REQUIRE(input.ConnectedUserCount() >= 1U);

      const ConnectedControllerInfo info = input.GetControllerInfo(0U);
      REQUIRE(info.connected);
      REQUIRE(info.kind == ControllerKind::kKeyboard);
      REQUIRE(info.vendor_name == "Keyboard");

      const auto all = input.GetAllControllerInfo();
      REQUIRE(all[0U].kind == ControllerKind::kKeyboard);

      std::vector<std::pair<std::uint32_t, bool>> guide_events;
      input.SetGuideButtonCallback(
          [&](std::uint32_t idx, bool pressed) { guide_events.emplace_back(idx, pressed); });

      REQUIRE(input.SetKeyState(xello::hid::mac_vk_space, true));
      REQUIRE(input.SetKeyState(xello::hid::mac_vk_w, true));

      XInputState st{};
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_a) != 0U);
      REQUIRE(st.gamepad.thumb_ly == xello::hid::xinput_thumb_max);

      // Auto-generated keystrokes from keyboard button + left-stick press
      // (`include_triggers_and_sticks = true` emits VK_PAD_LTHUMB_UP for W).
      XInputKeystroke ks{};
      REQUIRE(input.GetKeystroke(0U, 0U, &ks) == InputResult::kSuccess);
      REQUIRE(ks.virtual_key == xello::hid::xinput_vk_pad_a);
      REQUIRE(ks.flags == xello::hid::xinput_keystroke_keydown);
      REQUIRE(input.GetKeystroke(0U, 0U, &ks) == InputResult::kSuccess);
      REQUIRE(ks.virtual_key == xello::hid::xinput_vk_pad_lthumb_up);
      REQUIRE(ks.flags == xello::hid::xinput_keystroke_keydown);
      REQUIRE(input.GetKeystroke(0U, 0U, &ks) == InputResult::kEmpty);

      // Capabilities & SetState succeed cleanly on keyboard fallback.
      XInputCapabilities caps{};
      REQUIRE(input.GetCapabilities(0U, xello::hid::xinput_flag_gamepad, &caps) ==
              InputResult::kSuccess);
      REQUIRE(caps.flags == 0U);

      const XInputVibration vib{.left_motor_speed = 12345U, .right_motor_speed = 54321U};
      REQUIRE(input.SetState(0U, vib) == InputResult::kSuccess);
      REQUIRE(input.GetLastVibration(0U) == vib);

      // Escape triggers unified Guide callback.
      REQUIRE(input.SetKeyState(xello::hid::mac_vk_escape, true));
      REQUIRE(input.SetKeyState(xello::hid::mac_vk_escape, false));
      REQUIRE(guide_events.size() == 2U);

      input.ResetKeyboardState();

      // Disabling keyboard fallback disconnects slot 0.
      input.SetKeyboardFallbackEnabled(false);
      REQUIRE_FALSE(input.IsKeyboardFallbackEnabled());
      REQUIRE_FALSE(input.IsUserConnected(0U));
      REQUIRE(input.GetState(0U, &st) == InputResult::kDeviceNotConnected);
      REQUIRE(input.SetState(0U, vib) == InputResult::kDeviceNotConnected);
      REQUIRE(input.GetCapabilities(0U, 0U, &caps) == InputResult::kDeviceNotConnected);
      REQUIRE(input.GetKeystroke(0U, 0U, &ks) == InputResult::kDeviceNotConnected);

      input.SetKeyboardFallbackEnabled(true);
      REQUIRE(input.IsUserConnected(0U));
    }
  }

  SECTION("Physical controller takes priority over keyboard fallback on slot 0") {
    if (!has_physical_slot0) {
      REQUIRE(input.SetKeyState(xello::hid::mac_vk_x, true));  // Keyboard B pressed.
      const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
      REQUIRE(slot == 0);

      RawGamepadSample phys{};
      phys.kind = ControllerKind::kXbox;
      phys.buttons = xello::hid::xinput_button_y;
      REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(0U, phys));

      XInputState st{};
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      // Physical Y wins; keyboard B is suppressed while physical occupies slot 0.
      REQUIRE(st.gamepad.buttons == xello::hid::xinput_button_y);
      REQUIRE(input.GetControllerInfo(0U).kind == ControllerKind::kXbox);

      // Physical slot 0 vibration, capabilities, and Guide callback routing.
      XInputCapabilities phys_caps{};
      REQUIRE(input.GetCapabilities(0U, xello::hid::xinput_flag_gamepad, &phys_caps) ==
              InputResult::kSuccess);
      const XInputVibration phys_vib{.left_motor_speed = 11111U, .right_motor_speed = 22222U};
      REQUIRE(input.SetState(0U, phys_vib) == InputResult::kSuccess);
      REQUIRE(input.GetLastVibration(0U) == phys_vib);

      bool phys_guide_fired = false;
      input.SetGuideButtonCallback([&](std::uint32_t idx, bool pressed) {
        if (idx == 0U && pressed) {
          phys_guide_fired = true;
        }
      });
      input.gc_driver().TriggerGuideButtonForTesting(0U, true);
      input.gc_driver().TriggerGuideButtonForTesting(0U, false);
      REQUIRE(phys_guide_fired);

      REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(0U));

      // After physical detach, slot 0 falls back seamlessly to keyboard again.
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_b) != 0U);
      input.ResetKeyboardState();
    }
  }

  SECTION("Virtual state override, keystroke queue, latency telemetry, and Guide queries") {
    XInputGamepad virt{};
    virt.buttons = xello::hid::xinput_button_start;
    virt.thumb_rx = -16000;
    input.SetVirtualState(2U, virt);
    REQUIRE(input.IsUserConnected(2U));
    REQUIRE(input.GetControllerInfo(2U).vendor_name == "Virtual Controller");

    XInputState st{};
    REQUIRE(input.GetState(2U, &st) == InputResult::kSuccess);
    REQUIRE(st.gamepad == virt);

    XInputCapabilities caps{};
    REQUIRE(input.GetCapabilities(2U, 0U, &caps) == InputResult::kSuccess);
    REQUIRE((caps.flags & xello::hid::xinput_caps_ffb_supported) != 0U);
    REQUIRE(input.SetState(2U, XInputVibration{5000U, 6000U}) == InputResult::kSuccess);

    XInputKeystroke ks{};
    REQUIRE(input.GetKeystroke(xello::hid::user_index_any, 0U, &ks) == InputResult::kSuccess);
    REQUIRE(ks.user_index == 2U);
    REQUIRE(ks.virtual_key == xello::hid::xinput_vk_pad_start);

    XInputKeystroke manual{};
    manual.user_index = 2U;
    manual.virtual_key = xello::hid::xinput_vk_pad_y;
    manual.flags = xello::hid::xinput_keystroke_keydown;
    input.PushKeystroke(manual);
    REQUIRE(input.GetKeystroke(2U, 0U, &ks) == InputResult::kSuccess);
    REQUIRE(ks == manual);

    // Parameter validation & boundary checks.
    REQUIRE(input.GetState(0U, nullptr) == InputResult::kInvalidParameter);
    REQUIRE(input.GetCapabilities(0U, 0U, nullptr) == InputResult::kInvalidParameter);
    REQUIRE(input.GetCapabilities(0U, 0x20U, &caps) == InputResult::kInvalidParameter);
    REQUIRE(input.GetCapabilities(9U, 0U, &caps) == InputResult::kDeviceNotConnected);
    REQUIRE(input.GetKeystroke(0U, 0U, nullptr) == InputResult::kInvalidParameter);
    REQUIRE(input.GetState(9U, &st) == InputResult::kDeviceNotConnected);
    REQUIRE(input.SetState(9U, XInputVibration{}) == InputResult::kDeviceNotConnected);
    REQUIRE_FALSE(input.IsUserConnected(9U));
    REQUIRE_FALSE(input.GetControllerInfo(9U).connected);
    REQUIRE(input.GetLastVibration(9U) == XInputVibration{});
    input.SetVirtualState(9U, virt);
    input.ClearVirtualState(9U);
    REQUIRE_FALSE(input.HandleAppKitKeyEvent(nullptr));
    REQUIRE_FALSE(input.HandleGCKeyCode(99999, true));

    // Overflow keystroke queue past max_queued_keystrokes (128) to confirm ring eviction.
    for (std::uint16_t k = 0U; k < 135U; ++k) {
      XInputKeystroke filler{};
      filler.user_index = 2U;
      filler.virtual_key = xello::hid::xinput_vk_pad_a;
      filler.flags = xello::hid::xinput_keystroke_keydown;
      input.PushKeystroke(filler);
    }
    while (input.GetKeystroke(2U, 0U, &ks) == InputResult::kSuccess) {
    }

    // Latency telemetry sanity check (confirm << 4 ms synchronous read).
    input.ResetLatencyStats();
    REQUIRE(input.GetLatencyStats().avg_poll_duration_us() == 0.0);
    for (std::uint32_t i = 0U; i < 1000U; ++i) {
      REQUIRE(input.GetState(2U, &st) == InputResult::kSuccess);
    }
    const InputLatencyStats stats = input.GetLatencyStats();
    REQUIRE(stats.total_polls == 1000U);
    REQUIRE(stats.avg_poll_duration_us() < 100.0);
    REQUIRE(stats.max_poll_duration_us() < 4000.0);

    // macOS 27 Guide setting query & rumble / const sub-driver accessors.
    REQUIRE_FALSE(GuideButtonActionName(input.QueryGuideButtonSetting()).empty());
    REQUIRE(input.QueryGuideButtonSettingDetailed().action == input.QueryGuideButtonSetting());
    input.SetRumbleEnabled(false);
    REQUIRE_FALSE(input.IsRumbleEnabled());
    input.SetRumbleEnabled(true);
    REQUIRE(input.IsRumbleEnabled());
    input.SetGuideSettingsChangedCallback([](GuideButtonAction /*a*/) {});
    input.SetConnectionCallback(
        [](std::uint32_t /*u*/, bool /*c*/, const ConnectedControllerInfo& /*i*/) {});
    REQUIRE(input.SetImpulseTriggerVibration(9U, 0.0f, 0.0f) == InputResult::kDeviceNotConnected);
    REQUIRE(input.SetDualSenseAdaptiveTrigger(9U, false, AdaptiveTriggerConfig{}) ==
            InputResult::kDeviceNotConnected);
    const MacInputSystem& const_input = input;
    REQUIRE(const_input.gc_driver().IsInitialized());
    REQUIRE(const_input.keyboard_driver().IsInitialized());

    input.ClearVirtualState(2U);
    REQUIRE_FALSE(input.IsUserConnected(2U));
    if (!has_physical_slot0) {
      input.SetKeyboardFallbackEnabled(false);
      REQUIRE(input.GetKeystroke(xello::hid::user_index_any, 0U, &ks) ==
              InputResult::kDeviceNotConnected);
      input.SetKeyboardFallbackEnabled(true);
    }
  }

  input.Shutdown();
  REQUIRE_FALSE(input.IsInitialized());
}

TEST_CASE("HID ModuleName and NullInputSystem backwards compatibility", "[hid][null]") {
  REQUIRE(xello::hid::ModuleName() == "xello-hid");

  NullInputSystem null_hid;
  REQUIRE(null_hid.Initialize());
  REQUIRE(null_hid.IsInitialized());
  REQUIRE(null_hid.BackendName() == "null");
  REQUIRE(null_hid.IsUserConnected(0U));
  REQUIRE_FALSE(null_hid.IsUserConnected(1U));

  XInputGamepad gp{};
  gp.buttons = xello::hid::xinput_button_a;
  null_hid.SetVirtualState(0U, gp);

  XInputState st{};
  REQUIRE(null_hid.GetState(0U, &st) == InputResult::kSuccess);
  REQUIRE(st.packet_number == 1U);
  REQUIRE(st.gamepad == gp);

  REQUIRE(null_hid.SetState(0U, XInputVibration{100U, 200U}) == InputResult::kSuccess);
  REQUIRE(null_hid.GetLastVibration(0U) == XInputVibration{100U, 200U});

  XInputCapabilities caps{};
  REQUIRE(null_hid.GetCapabilities(0U, 0U, &caps) == InputResult::kSuccess);
  REQUIRE(caps.type == xello::hid::xinput_devtype_gamepad);

  XInputKeystroke ks{};
  ks.user_index = 0U;
  ks.virtual_key = xello::hid::xinput_vk_pad_a;
  ks.flags = xello::hid::xinput_keystroke_keydown;
  null_hid.PushVirtualKeystroke(ks);

  XInputKeystroke out_ks{};
  REQUIRE(null_hid.GetKeystroke(xello::hid::user_index_any, 0U, &out_ks) == InputResult::kSuccess);
  REQUIRE(out_ks == ks);
  REQUIRE(null_hid.GetKeystroke(0U, 0U, &out_ks) == InputResult::kEmpty);

  null_hid.SetUserConnected(0U, false);
  REQUIRE(null_hid.GetState(0U, &st) == InputResult::kDeviceNotConnected);
  null_hid.Shutdown();
  REQUIRE_FALSE(null_hid.IsInitialized());
}

TEST_CASE("GCInputDriver and MacInputSystem emit physical gamepad VK_PAD keystrokes",
          "[hid][gc_driver][mac_input][sprint5]") {
  MacInputConfig cfg{};
  cfg.apply_cvar_overrides = false;
  cfg.keyboard_enabled = false;
  cfg.keyboard_config.enabled = false;
  cfg.keyboard_config.install_appkit_monitor = false;
  cfg.keyboard_config.enable_gc_keyboard = false;

  MacInputSystem input(cfg);
  REQUIRE(input.Initialize());

  const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
  if (slot >= 0) {
    const auto u_slot = static_cast<std::uint32_t>(slot);

    // Parameter validation on MacInputSystem::GetKeystroke (XINPUT_FLAG_GAMEPAD vs KEYBOARD).
    XInputKeystroke dummy{};
    CHECK(input.GetKeystroke(u_slot, 0U, nullptr) == InputResult::kInvalidParameter);
    CHECK(input.GetKeystroke(u_slot, 0x20U, &dummy) == InputResult::kInvalidParameter);
    CHECK(input.GetKeystroke(9U, 0U, &dummy) == InputResult::kDeviceNotConnected);
    CHECK(input.GetKeystroke(u_slot, 0U, &dummy) == InputResult::kEmpty);

    // 1. Press A, Y, LB, Start, L3, LT, RT, LThumb Up-Left, RThumb Down-Right.
    RawGamepadSample s1{};
    s1.kind = ControllerKind::kXbox;
    s1.buttons = static_cast<std::uint16_t>(
        static_cast<std::uint32_t>(xello::hid::xinput_button_a) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_y) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_left_shoulder) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_start) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_left_thumb));
    s1.left_trigger = 0.85f;
    s1.right_trigger = 0.90f;
    s1.left_stick_x = -0.9f;
    s1.left_stick_y = 0.9f;
    s1.right_stick_x = 0.9f;
    s1.right_stick_y = -0.9f;
    REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_slot, s1));

    const auto drain_mac_ks = [&]() {
      std::vector<XInputKeystroke> out;
      XInputKeystroke ks{};
      while (input.GetKeystroke(u_slot, xello::hid::xinput_flag_gamepad, &ks) ==
             InputResult::kSuccess) {
        out.push_back(ks);
      }
      return out;
    };

    // Keyboard-only flag MUST NOT steal or emit gamepad VK_PAD_* keystrokes.
    CHECK(input.GetKeystroke(u_slot, xello::hid::xinput_flag_keyboard, &dummy) ==
          InputResult::kEmpty);

    const std::vector<XInputKeystroke> drv_down = drain_mac_ks();
    REQUIRE(drv_down.size() == 9U);

    const auto contains_ks = [](const std::vector<XInputKeystroke>& list, std::uint16_t vk,
                                std::uint16_t flags, std::uint32_t user) {
      for (const auto& item : list) {
        if (item.virtual_key == vk && item.flags == flags &&
            item.user_index == static_cast<std::uint8_t>(user)) {
          return true;
        }
      }
      return false;
    };

    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_a, xello::hid::xinput_keystroke_keydown,
                      u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_y, xello::hid::xinput_keystroke_keydown,
                      u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_lshoulder,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_start,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_lthumb_press,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_ltrigger,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_rtrigger,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_lthumb_upleft,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_down, xello::hid::xinput_vk_pad_rthumb_downright,
                      xello::hid::xinput_keystroke_keydown, u_slot));

    // 2. Rotate sticks to LThumb Right & RThumb Up (verifies KEYUP of old octant + KEYDOWN of new)
    //    and release buttons/triggers while pressing D-pad Up + B + RB + Back + R3.
    RawGamepadSample s2{};
    s2.kind = ControllerKind::kXbox;
    s2.buttons = static_cast<std::uint16_t>(
        static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_up) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_b) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_right_shoulder) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_back) |
        static_cast<std::uint32_t>(xello::hid::xinput_button_right_thumb));
    s2.left_stick_x = 1.0f;
    s2.left_stick_y = 0.0f;
    s2.right_stick_x = 0.0f;
    s2.right_stick_y = 1.0f;
    REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_slot, s2));

    const std::vector<XInputKeystroke> drv_step2 = drain_mac_ks();
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_a, xello::hid::xinput_keystroke_keyup,
                      u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_ltrigger,
                      xello::hid::xinput_keystroke_keyup, u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_rtrigger,
                      xello::hid::xinput_keystroke_keyup, u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_lthumb_upleft,
                      xello::hid::xinput_keystroke_keyup, u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_lthumb_right,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_rthumb_downright,
                      xello::hid::xinput_keystroke_keyup, u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_rthumb_up,
                      xello::hid::xinput_keystroke_keydown, u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_b, xello::hid::xinput_keystroke_keydown,
                      u_slot));
    CHECK(contains_ks(drv_step2, xello::hid::xinput_vk_pad_dpad_up,
                      xello::hid::xinput_keystroke_keydown, u_slot));

    // 3. Return everything to neutral -> KEYUP for all remaining controls.
    RawGamepadSample neutral{};
    neutral.kind = ControllerKind::kXbox;
    REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_slot, neutral));
    const std::vector<XInputKeystroke> drv_up = drain_mac_ks();
    CHECK(contains_ks(drv_up, xello::hid::xinput_vk_pad_lthumb_right,
                      xello::hid::xinput_keystroke_keyup, u_slot));
    CHECK(contains_ks(drv_up, xello::hid::xinput_vk_pad_rthumb_up,
                      xello::hid::xinput_keystroke_keyup, u_slot));
    CHECK(contains_ks(drv_up, xello::hid::xinput_vk_pad_b, xello::hid::xinput_keystroke_keyup,
                      u_slot));

    REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(u_slot));
  }

  input.Shutdown();
}

TEST_CASE(
    "Scaled-radial thumbstick deadzone, response curve, outer saturation, and trigger calibration",
    "[hid][mapping][sprint8]") {
  SECTION(
      "Scaled-radial deadzone eliminates hard-step jump at edge while keeping exact endpoints") {
    constexpr std::int16_t dz = xello::hid::xinput_left_thumb_deadzone;  // 7849
    const float dz_norm = static_cast<float>(dz) / 32767.0f;

    // Exact 0 inside and right at the deadzone radius.
    const auto inside =
        ApplyStickDeadzone(dz_norm * 0.999f, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0);
    CHECK(inside.x == 0);
    CHECK(inside.y == 0);

    // Just outside the deadzone edge: tiny smooth deflection (NO hard jump of ~7849!).
    const auto edge =
        ApplyStickDeadzone(dz_norm + 0.001f, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0);
    CHECK(edge.x > 0);
    CHECK(edge.x < 120);
    CHECK(edge.y == 0);

    // Strictly monotonic ramp from deadzone edge to 1.0 with bounded per-step delta.
    std::int16_t prev_x = 0;
    for (int step = 1; step <= 200; ++step) {
      const float frac = static_cast<float>(step) / 200.0f;
      const float raw_x = dz_norm + (frac * (1.0f - dz_norm));
      const auto out = ApplyStickDeadzone(raw_x, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0);
      CHECK(out.x >= prev_x);
      CHECK((out.x - prev_x) < 300);
      prev_x = out.x;
    }
    CHECK(prev_x == xello::hid::xinput_thumb_max);

    // Exact full saturation at all 4 cardinal extremes (+32767 / -32768).
    CHECK(ApplyStickDeadzone(1.0f, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0).x ==
          xello::hid::xinput_thumb_max);
    CHECK(ApplyStickDeadzone(-1.0f, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0).x ==
          xello::hid::xinput_thumb_min);
    CHECK(ApplyStickDeadzone(0.0f, 1.0f, dz, DeadzoneMode::kRadial, 1.0f, 0).y ==
          xello::hid::xinput_thumb_max);
    CHECK(ApplyStickDeadzone(0.0f, -1.0f, dz, DeadzoneMode::kRadial, 1.0f, 0).y ==
          xello::hid::xinput_thumb_min);

    // Radial isotropy: 45-degree diagonal deflection produces equal output radius to cardinal.
    constexpr float inv_sqrt2 = 0.70710678f;
    const float test_mag = 0.65f;
    const auto card = ApplyStickDeadzone(test_mag, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0);
    const auto diag = ApplyStickDeadzone(test_mag * inv_sqrt2, test_mag * inv_sqrt2, dz,
                                         DeadzoneMode::kRadial, 1.0f, 0);
    const double diag_mag = std::hypot(static_cast<double>(diag.x), static_cast<double>(diag.y));
    CHECK(diag_mag == Catch::Approx(static_cast<double>(card.x)).margin(2.0));
  }

  SECTION("Response curve exponent and outer deadzone calibrate steering/aiming smoothly") {
    constexpr std::int16_t dz = xello::hid::xinput_left_thumb_deadzone;
    const auto linear_mid = ApplyStickDeadzone(0.6f, 0.0f, dz, DeadzoneMode::kRadial, 1.0f, 0);
    const auto fine_mid = ApplyStickDeadzone(0.6f, 0.0f, dz, DeadzoneMode::kRadial, 1.8f, 0);
    const auto fast_mid = ApplyStickDeadzone(0.6f, 0.0f, dz, DeadzoneMode::kRadial, 0.6f, 0);
    CHECK(fine_mid.x > 0);
    CHECK(fine_mid.x < linear_mid.x);
    CHECK(fast_mid.x > linear_mid.x);
    CHECK(fast_mid.x < xello::hid::xinput_thumb_max);

    // Both curves still hit exact ±32767 / -32768 at full deflection.
    CHECK(ApplyStickDeadzone(1.0f, 0.0f, dz, DeadzoneMode::kRadial, 1.8f, 0).x ==
          xello::hid::xinput_thumb_max);
    CHECK(ApplyStickDeadzone(-1.0f, 0.0f, dz, DeadzoneMode::kRadial, 1.8f, 0).x ==
          xello::hid::xinput_thumb_min);

    // Outer deadzone of 1639 (~5%) reaches exact full saturation at 0.95 deflection.
    constexpr std::int16_t outer_5pct = 1639;
    CHECK(ApplyStickDeadzone(0.95f, 0.0f, dz, DeadzoneMode::kRadial, 1.5f, outer_5pct).x ==
          xello::hid::xinput_thumb_max);
    CHECK(ApplyStickDeadzone(-0.95f, 0.0f, dz, DeadzoneMode::kRadial, 1.5f, outer_5pct).x ==
          xello::hid::xinput_thumb_min);
  }

  SECTION("Analog trigger scaling maps smoothly into [0..255] with curve calibration") {
    constexpr std::uint8_t thr = xello::hid::xinput_trigger_threshold;  // 30
    CHECK(xello::hid::NormalizeTrigger(static_cast<float>(thr) / 255.0f, thr, 1.0f) == 0U);
    // Just above threshold starts cleanly near 1..3 (no big jump of 30!).
    const std::uint8_t edge =
        xello::hid::NormalizeTrigger(static_cast<float>(thr + 1U) / 255.0f, thr, 1.0f);
    CHECK(edge >= 1U);
    CHECK(edge <= 3U);

    // Monotonic progression to exact 255.
    std::uint8_t prev = 0U;
    for (int i = 0; i <= 255; ++i) {
      const std::uint8_t val =
          xello::hid::NormalizeTrigger(static_cast<float>(i) / 255.0f, thr, 1.0f);
      CHECK(val >= prev);
      CHECK(static_cast<int>(val - prev) <= 2);
      prev = val;
    }
    CHECK(prev == 255U);

    // Soft throttle curve (exponent 1.8) gives finer low-end control and still hits exact 255.
    const std::uint8_t lin_half = xello::hid::NormalizeTrigger(0.5f, thr, 1.0f);
    const std::uint8_t soft_half = xello::hid::NormalizeTrigger(0.5f, thr, 1.8f);
    CHECK(soft_half > 0U);
    CHECK(soft_half < lin_half);
    CHECK(xello::hid::NormalizeTrigger(1.0f, thr, 1.8f) == 255U);
  }
}

TEST_CASE("4-player GCController hot-plug churn, slot reuse, haptic teardown, and keystroke purge",
          "[hid][gc_driver][mac_input][sprint8]") {
  MacInputConfig cfg{};
  cfg.apply_cvar_overrides = false;
  cfg.keyboard_enabled = false;
  cfg.keyboard_config.enabled = false;
  cfg.keyboard_config.install_appkit_monitor = false;
  cfg.keyboard_config.enable_gc_keyboard = false;

  MacInputSystem input(cfg);
  REQUIRE(input.Initialize());

  std::vector<std::pair<std::uint32_t, bool>> conn_log;
  input.SetConnectionCallback(
      [&](std::uint32_t idx, bool connected, const ConnectedControllerInfo& /*info*/) {
        conn_log.emplace_back(idx, connected);
      });

  std::vector<std::uint32_t> attached_slots;
  while (input.gc_driver().ConnectedCount() < xello::hid::max_input_users) {
    const std::int32_t s = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(s >= 0);
    attached_slots.push_back(static_cast<std::uint32_t>(s));
  }
  REQUIRE(input.gc_driver().ConnectedCount() == xello::hid::max_input_users);

  // Attach synthetic haptics and drive rumble + unconsumed keystrokes across all 4 slots.
  for (const std::uint32_t s : attached_slots) {
    REQUIRE(input.gc_driver().AttachSyntheticHapticsForTesting(s, true, false));
    REQUIRE(input.SetState(s, XInputVibration{24000U, 12000U}) == InputResult::kSuccess);
    RawGamepadSample sample{};
    sample.kind = ControllerKind::kXbox;
    sample.buttons = xello::hid::xinput_button_a;
    REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(s, sample));
    (void)input.gc_driver().QuerySyntheticHapticsMetricsForTesting(s);
  }

  // Disconnect middle slots (1 and 2 if synthetically attached) while leaving their keystrokes
  // unread; verify clean teardown, kDeviceNotConnected, and stale keystroke purge.
  std::vector<std::uint32_t> detached_mid;
  for (const std::uint32_t s : attached_slots) {
    if (s == 1U || s == 2U) {
      REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(s));
      detached_mid.push_back(s);
      CHECK_FALSE(input.IsUserConnected(s));
      CHECK(input.SetState(s, XInputVibration{1000U, 1000U}) == InputResult::kDeviceNotConnected);
      XInputState st{};
      CHECK(input.GetState(s, &st) == InputResult::kDeviceNotConnected);
    }
  }

  // Re-attach replacements -> freed slots MUST be reused cleanly with ZERO stale keystrokes!
  for (const std::uint32_t expected_slot : detached_mid) {
    const std::int32_t reused = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(reused == static_cast<std::int32_t>(expected_slot));
    const auto u_reused = static_cast<std::uint32_t>(reused);
    REQUIRE(input.gc_driver().AttachSyntheticHapticsForTesting(u_reused, true, false));
    XInputKeystroke ks{};
    CHECK(input.GetKeystroke(u_reused, 0U, &ks) == InputResult::kEmpty);

    // Fresh input & rumble work immediately on the reused slot.
    RawGamepadSample fresh{};
    fresh.kind = ControllerKind::kDualSense;
    fresh.buttons = xello::hid::xinput_button_b;
    REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_reused, fresh));
    CHECK(input.GetKeystroke(u_reused, 0U, &ks) == InputResult::kSuccess);
    CHECK(ks.virtual_key == xello::hid::xinput_vk_pad_b);
    CHECK(ks.flags == xello::hid::xinput_keystroke_keydown);
    CHECK(input.SetState(u_reused, XInputVibration{32000U, 16000U}) == InputResult::kSuccess);
    const auto m = input.gc_driver().QuerySyntheticHapticsMetricsForTesting(u_reused);
    CHECK(m.last_left_intensity == Catch::Approx(32000.0f / 65535.0f).margin(0.002f));
  }

  // Multi-round rapid attach/detach stability churn across all synthetic slots.
  for (int round = 0; round < 3; ++round) {
    for (const std::uint32_t s : attached_slots) {
      REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(s));
    }
    for (std::uint32_t& slot_ref : attached_slots) {
      const std::int32_t s = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
      REQUIRE(s >= 0);
      slot_ref = static_cast<std::uint32_t>(s);
    }
  }

  for (const std::uint32_t s : attached_slots) {
    REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(s));
  }
  CHECK(conn_log.size() >= attached_slots.size() * 2U);

  input.Shutdown();
}

TEST_CASE("60 Hz dual-motor rumble update coalescing and redundant-parameter suppression",
          "[hid][gc_driver][haptics][sprint8]") {
  SECTION("HapticMotorStateMachine suppresses redundant sub-epsilon updates but preserves 0 stop") {
    HapticMotorStateMachine sm(0.25f);
    const auto a1 = sm.PlanUpdate(0.5f, 0.25f, /*has_player=*/true);
    REQUIRE(a1.should_send_params);
    sm.MarkEngineStarted();
    sm.MarkPlayerStarted();
    sm.MarkParamsSent(0.5f, 0.25f);

    // Identical or sub-epsilon update is suppressed (0 CoreHaptics IPC calls).
    CHECK_FALSE(sm.PlanUpdate(0.5f, 0.25f, true).should_send_params);
    CHECK_FALSE(sm.PlanUpdate(0.5002f, 0.25f, true).should_send_params);

    // Meaningful intensity delta triggers a parameter update without restarting engine/player.
    const auto a2 = sm.PlanUpdate(0.55f, 0.25f, true);
    CHECK_FALSE(a2.should_start_engine);
    CHECK_FALSE(a2.should_start_player);
    CHECK(a2.should_send_params);
    sm.MarkParamsSent(0.55f, 0.25f);

    // Explicit silence from tiny non-zero value is NEVER suppressed.
    sm.MarkParamsSent(0.001f, 0.25f);
    const auto a_stop = sm.PlanUpdate(0.0f, 0.25f, true);
    CHECK(a_stop.should_send_params);
    CHECK(a_stop.intensity == 0.0f);
    sm.MarkParamsSent(0.0f, 0.25f);
    CHECK_FALSE(sm.PlanUpdate(0.0f, 0.25f, true).should_send_params);
  }

  SECTION("GCInputDriver coalesces rapid 60 Hz dual-motor updates without engine restarts") {
    GCDriverConfig cfg{};
    cfg.enable_haptics = true;
    GCInputDriver driver(cfg);
    REQUIRE(driver.Initialize());

    const std::int32_t slot = driver.AttachSyntheticSnapshotControllerForTesting();
    if (slot >= 0) {
      const auto u_slot = static_cast<std::uint32_t>(slot);
      REQUIRE(driver.AttachSyntheticHapticsForTesting(u_slot, true, false));

      // Prime engines once.
      REQUIRE(driver.SetVibration(u_slot, XInputVibration{16384U, 8192U}) == InputResult::kSuccess);
      const auto after_prime = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
      REQUIRE(after_prime.engine_starts == 2U);
      REQUIRE(after_prime.player_starts == 2U);

      // Fire 60 rapid consecutive 60 Hz motor updates back-to-back.
      for (std::uint32_t frame = 1U; frame <= 60U; ++frame) {
        const auto left = static_cast<std::uint16_t>(10000U + (frame * 800U));
        const auto right = static_cast<std::uint16_t>(5000U + (frame * 500U));
        REQUIRE(driver.SetVibration(u_slot, XInputVibration{left, right}) == InputResult::kSuccess);
      }
      const auto after_burst = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);

      // Zero engine or player restarts across the entire 60-update stream.
      CHECK(after_burst.engine_starts == 2U);
      CHECK(after_burst.player_starts == 2U);
      // Final delivered intensities MUST exactly match frame 60 (58000 / 65535, 35000 / 65535).
      CHECK(after_burst.last_left_intensity == Catch::Approx(58000.0f / 65535.0f).margin(0.002f));
      CHECK(after_burst.last_right_intensity == Catch::Approx(35000.0f / 65535.0f).margin(0.002f));
      CHECK((after_burst.scheduled_dispatches + after_burst.coalesced_updates) >= 60U);

      // Repeated identical updates MUST emit zero extra CoreHaptics dynamic parameter sends.
      const std::uint32_t dyn_before_dup = after_burst.dynamic_updates;
      for (int i = 0; i < 20; ++i) {
        REQUIRE(driver.SetVibration(u_slot, XInputVibration{58000U, 35000U}) ==
                InputResult::kSuccess);
      }
      CHECK(driver.QuerySyntheticHapticsMetricsForTesting(u_slot).dynamic_updates ==
            dyn_before_dup);

      // Explicit zero vibration cleanly silences both motors.
      REQUIRE(driver.SetVibration(u_slot, XInputVibration{0U, 0U}) == InputResult::kSuccess);
      const auto after_zero = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
      CHECK(after_zero.last_left_intensity == 0.0f);
      CHECK(after_zero.last_right_intensity == 0.0f);

      REQUIRE(driver.DetachSyntheticSnapshotControllerForTesting(u_slot));
    }

    driver.Shutdown();
  }
}

TEST_CASE("VK_PAD keystroke synthesis, thumbstick hysteresis, and menu auto-repeat timing",
          "[hid][keystroke][sprint8]") {
  SECTION("Thumbstick virtual-key classifier enforces Schmitt-trigger hysteresis") {
    // Neutral -> below engage threshold (16384) stays 0.
    CHECK(xello::hid::ClassifyThumbstickVirtualKey(15000, 0, /*right_stick=*/false, 0U) == 0U);
    // Above engage threshold engages Left Thumbstick Right.
    const std::uint16_t engaged =
        xello::hid::ClassifyThumbstickVirtualKey(17000, 0, /*right_stick=*/false, 0U);
    CHECK(engaged == xello::hid::xinput_vk_pad_lthumb_right);
    // Slight jitter back down to 14000 (> release 12288) stays engaged (no chatter!).
    CHECK(xello::hid::ClassifyThumbstickVirtualKey(14000, 0, /*right_stick=*/false, engaged) ==
          xello::hid::xinput_vk_pad_lthumb_right);
    // Dropping below release threshold (12288) cleanly releases.
    CHECK(xello::hid::ClassifyThumbstickVirtualKey(11000, 0, /*right_stick=*/false, engaged) == 0U);
  }

  SECTION("KeystrokeSynthesizer produces exact 400 ms delay + 100 ms interval auto-repeat") {
    xello::hid::KeystrokeSynthesizer synth{};
    std::array<XInputKeystroke, 16U> events{};
    XInputGamepad gp{};
    gp.buttons = xello::hid::xinput_button_dpad_down;

    constexpr std::uint64_t ms_ns = 1'000'000ULL;
    const std::size_t n0 =
        synth.ProcessGamepadState(0U, gp, 30U, 1000ULL * ms_ns, events.data(), events.size(), true);
    REQUIRE(n0 == 1U);
    CHECK(events[0U].virtual_key == xello::hid::xinput_vk_pad_dpad_down);
    CHECK(events[0U].flags == xello::hid::xinput_keystroke_keydown);

    XInputKeystroke rep{};
    // Before 400 ms initial delay: no repeat yet.
    CHECK_FALSE(synth.PollRepeat(0U, 1399ULL * ms_ns, &rep));
    // At exact 400 ms: first repeat fires with KEYDOWN | REPEAT.
    REQUIRE(synth.PollRepeat(0U, 1400ULL * ms_ns, &rep));
    CHECK(rep.virtual_key == xello::hid::xinput_vk_pad_dpad_down);
    CHECK(rep.flags ==
          (xello::hid::xinput_keystroke_keydown | xello::hid::xinput_keystroke_repeat));

    // Before 100 ms repeat interval: no repeat yet.
    CHECK_FALSE(synth.PollRepeat(0U, 1499ULL * ms_ns, &rep));
    // At 500 ms: second repeat fires.
    REQUIRE(synth.PollRepeat(0U, 1500ULL * ms_ns, &rep));
    CHECK(rep.virtual_key == xello::hid::xinput_vk_pad_dpad_down);

    // Long stall (e.g. 5000 ms) emits 1 repeat and clamps schedule (no backlog burst).
    REQUIRE(synth.PollRepeat(0U, 5000ULL * ms_ns, &rep));
    CHECK_FALSE(synth.PollRepeat(0U, 5050ULL * ms_ns, &rep));

    // Release emits KEYUP and cancels auto-repeat.
    gp.buttons = 0U;
    const std::size_t n1 =
        synth.ProcessGamepadState(0U, gp, 30U, 5060ULL * ms_ns, events.data(), events.size(), true);
    REQUIRE(n1 == 1U);
    CHECK(events[0U].virtual_key == xello::hid::xinput_vk_pad_dpad_down);
    CHECK(events[0U].flags == xello::hid::xinput_keystroke_keyup);
    CHECK_FALSE(synth.PollRepeat(0U, 6000ULL * ms_ns, &rep));
  }

  SECTION("MacInputSystem synthesizes live menu auto-repeat for held D-pad and thumbsticks") {
    MacInputConfig cfg{};
    cfg.apply_cvar_overrides = false;
    cfg.keyboard_enabled = false;
    cfg.keyboard_config.enabled = false;
    cfg.keyboard_config.install_appkit_monitor = false;
    cfg.keyboard_config.enable_gc_keyboard = false;

    MacInputSystem input(cfg);
    REQUIRE(input.Initialize());

    xello::hid::KeystrokeRepeatConfig fast_rep{};
    fast_rep.initial_delay_ns = 15'000'000ULL;    // 15 ms for fast deterministic test
    fast_rep.repeat_interval_ns = 10'000'000ULL;  // 10 ms repeat interval
    fast_rep.enabled = true;
    input.SetKeystrokeRepeatConfig(fast_rep);
    CHECK(input.GetKeystrokeRepeatConfig() == fast_rep);

    const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
    if (slot >= 0) {
      const auto u_slot = static_cast<std::uint32_t>(slot);

      // Hold Left Thumbstick Down (classic Xbox 360 menu scrolling).
      RawGamepadSample hold_stick{};
      hold_stick.kind = ControllerKind::kXbox;
      hold_stick.left_stick_y = -0.95f;
      REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_slot, hold_stick));

      XInputKeystroke ks{};
      REQUIRE(input.GetKeystroke(u_slot, 0U, &ks) == InputResult::kSuccess);
      CHECK(ks.virtual_key == xello::hid::xinput_vk_pad_lthumb_down);
      CHECK(ks.flags == xello::hid::xinput_keystroke_keydown);
      CHECK(input.GetKeystroke(u_slot, 0U, &ks) == InputResult::kEmpty);

      // Wait past initial delay and verify KEYDOWN | REPEAT fires automatically.
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
      REQUIRE(input.GetKeystroke(u_slot, 0U, &ks) == InputResult::kSuccess);
      CHECK(ks.virtual_key == xello::hid::xinput_vk_pad_lthumb_down);
      CHECK(ks.flags ==
            (xello::hid::xinput_keystroke_keydown | xello::hid::xinput_keystroke_repeat));

      // Release stick -> KEYUP and no further repeats.
      RawGamepadSample neutral{};
      neutral.kind = ControllerKind::kXbox;
      REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_slot, neutral));
      REQUIRE(input.GetKeystroke(u_slot, 0U, &ks) == InputResult::kSuccess);
      CHECK(ks.virtual_key == xello::hid::xinput_vk_pad_lthumb_down);
      CHECK(ks.flags == xello::hid::xinput_keystroke_keyup);

      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      CHECK(input.GetKeystroke(u_slot, 0U, &ks) == InputResult::kEmpty);

      REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(u_slot));
    }

    input.Shutdown();
  }
}

TEST_CASE(
    "Sprint13 [P1-HID-01..03][P2-HID-04]: 0-deadzone raw parity, opt-in deadzone + GetRawState, "
    "Cmd+F non-sticking, focus-resign reset, keystroke flags, StartPlayer recovery & Guide guard",
    "[hid][sprint13]") {
  // 1. [P1-HID-01] Default 0 deadzone passes small stick & trigger counts 1:1, while explicit
  //    non-zero host deadzones rescale GetState AND preserve raw pre-deadzone counts in
  //    GetRawState.
  SECTION("0 default deadzone passthrough vs explicit non-zero deadzone + GetRawState") {
    RawGamepadSample small{};
    small.kind = ControllerKind::kXbox;
    small.left_stick_x = 0.10f;           // ~3277 (well inside legacy 7849 deadzone!)
    small.right_stick_y = -0.15f;         // ~-4915 (inside legacy 8689 deadzone!)
    small.left_trigger = 15.0f / 255.0f;  // 15 (inside legacy 30 threshold!)

    // Default config (deadzones = 0): exact 1:1 passthrough!
    const XInputGamepad raw_gp = xello::hid::ConvertRawSampleToXInputGamepad(small);
    CHECK(raw_gp.thumb_lx == 3277);
    CHECK(raw_gp.thumb_ry == -4915);
    CHECK(raw_gp.left_trigger == 15U);

    // Explicit non-zero user deadzone configuration zeros small inputs and rescales larger ones.
    GamepadMappingConfig user_dz{};
    user_dz.left_deadzone = xello::hid::xinput_left_thumb_deadzone;
    user_dz.right_deadzone = xello::hid::xinput_right_thumb_deadzone;
    user_dz.trigger_threshold = xello::hid::xinput_trigger_threshold;
    const XInputGamepad filtered_gp = xello::hid::ConvertRawSampleToXInputGamepad(small, user_dz);
    CHECK(filtered_gp.thumb_lx == 0);
    CHECK(filtered_gp.thumb_ry == 0);
    CHECK(filtered_gp.left_trigger == 0U);

    // Live MacInputSystem preserves raw counts in GetRawState even when user configures deadzone.
    MacInputConfig cfg{};
    cfg.apply_cvar_overrides = false;
    cfg.keyboard_enabled = false;
    cfg.gc_config.enable_haptics = false;
    cfg.gc_config.enable_guide_button_capture = false;
    cfg.gc_config.mapping = user_dz;
    MacInputSystem input(cfg);
    REQUIRE(input.Initialize());
    const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
    if (slot >= 0) {
      const auto u_slot = static_cast<std::uint32_t>(slot);
      REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(u_slot, small));
      XInputState state{};
      XInputState raw_state{};
      REQUIRE(input.GetState(u_slot, &state) == InputResult::kSuccess);
      REQUIRE(input.GetRawState(u_slot, &raw_state) == InputResult::kSuccess);
      CHECK(state.gamepad.thumb_lx == 0);
      CHECK(state.gamepad.thumb_ry == 0);
      CHECK(state.gamepad.left_trigger == 0U);
      CHECK(raw_state.gamepad.thumb_lx == 3277);
      CHECK(raw_state.gamepad.thumb_ry == -4915);
      CHECK(raw_state.gamepad.left_trigger == 15U);
      REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(u_slot));
    }
    input.Shutdown();
  }

  // 2. [P1-HID-02] Cmd+F (Command-modified KeyDown) ignored + resign-active / resign-key reset.
  SECTION("Cmd+F does not stick right trigger and resign notifications release held keys") {
    KeyboardDriverConfig kb_cfg{};
    kb_cfg.enabled = true;
    kb_cfg.install_appkit_monitor = false;
    kb_cfg.enable_gc_keyboard = false;
    KeyboardDriver kb(kb_cfg);
    REQUIRE(kb.Initialize());

    // mac_vk_f is bound to right_trigger by default; Cmd+F MUST be ignored so RT never sticks!
    CHECK_FALSE(kb.DispatchSyntheticAppKitKeyEventForTesting(
        xello::hid::mac_vk_f, /*key_down=*/true, /*command_modifier=*/true));
    XInputState st{};
    REQUIRE(kb.GetState(&st) == InputResult::kSuccess);
    CHECK(st.gamepad.right_trigger == 0U);

    // Normal F KeyDown activates RT, then NSApplicationDidResignActiveNotification resets it!
    REQUIRE(kb.DispatchSyntheticAppKitKeyEventForTesting(xello::hid::mac_vk_f, /*key_down=*/true,
                                                         /*command_modifier=*/false));
    REQUIRE(kb.GetState(&st) == InputResult::kSuccess);
    CHECK(st.gamepad.right_trigger == 255U);

    kb.PostResignNotificationForTesting(/*window_resign=*/false);
    REQUIRE(kb.GetState(&st) == InputResult::kSuccess);
    CHECK(st.gamepad.right_trigger == 0U);

    // Hold W (left stick up), then NSWindowDidResignKeyNotification releases all keys cleanly!
    REQUIRE(kb.DispatchSyntheticAppKitKeyEventForTesting(xello::hid::mac_vk_w, /*key_down=*/true,
                                                         /*command_modifier=*/false));
    REQUIRE(kb.GetState(&st) == InputResult::kSuccess);
    CHECK(st.gamepad.thumb_ly == xello::hid::xinput_thumb_max);

    kb.PostResignNotificationForTesting(/*window_resign=*/true);
    REQUIRE(kb.GetState(&st) == InputResult::kSuccess);
    CHECK(st.gamepad.thumb_ly == 0);
    kb.Shutdown();
  }

  // 3. [P1-HID-03] Keyboard & VirtualState emit trigger/stick keystrokes, and GetKeystroke honors
  //    XINPUT_FLAG_GAMEPAD (0x01) vs XINPUT_FLAG_KEYBOARD (0x02).
  SECTION("Keyboard/virtual trigger+stick keystrokes and GAMEPAD vs KEYBOARD flag filtering") {
    MacInputConfig cfg{};
    cfg.apply_cvar_overrides = false;
    cfg.keyboard_enabled = true;
    cfg.gc_config.enable_haptics = false;
    cfg.gc_config.enable_guide_button_capture = false;
    cfg.keyboard_config.install_appkit_monitor = false;
    cfg.keyboard_config.enable_gc_keyboard = false;
    MacInputSystem input(cfg);
    REQUIRE(input.Initialize());

    // Keyboard F (RT) and W (LThumb Up) MUST synthesize trigger & stick VK_PAD_* keystrokes.
    REQUIRE(input.SetKeyState(xello::hid::mac_vk_f, true));
    REQUIRE(input.SetKeyState(xello::hid::mac_vk_w, true));

    // XINPUT_FLAG_KEYBOARD (0x02) must NOT return gamepad VK_PAD_* keystrokes!
    XInputKeystroke ks{};
    CHECK(input.GetKeystroke(0U, xello::hid::xinput_flag_keyboard, &ks) == InputResult::kEmpty);

    // Push a non-gamepad USB/chatpad keyboard event and verify XINPUT_FLAG_KEYBOARD pops ONLY it.
    input.PushKeystroke(XInputKeystroke{
        .virtual_key = 0x0041U,  // 'A' keyboard VK
        .unicode = 'A',
        .flags = xello::hid::xinput_keystroke_keydown,
        .user_index = 0U,
        .hid_code = 0x04U,
    });
    REQUIRE(input.GetKeystroke(0U, xello::hid::xinput_flag_keyboard, &ks) == InputResult::kSuccess);
    CHECK(ks.virtual_key == 0x0041U);
    CHECK(input.GetKeystroke(0U, xello::hid::xinput_flag_keyboard, &ks) == InputResult::kEmpty);

    // Now XINPUT_FLAG_GAMEPAD (0x01) pops the queued keyboard-mapped RT & LThumb Up keystrokes!
    bool saw_rtrigger = false;
    bool saw_lthumb_up = false;
    while (input.GetKeystroke(0U, xello::hid::xinput_flag_gamepad, &ks) == InputResult::kSuccess) {
      if (ks.virtual_key == xello::hid::xinput_vk_pad_rtrigger &&
          ks.flags == xello::hid::xinput_keystroke_keydown) {
        saw_rtrigger = true;
      }
      if (ks.virtual_key == xello::hid::xinput_vk_pad_lthumb_up &&
          ks.flags == xello::hid::xinput_keystroke_keydown) {
        saw_lthumb_up = true;
      }
    }
    CHECK(saw_rtrigger);
    CHECK(saw_lthumb_up);

    // SetVirtualState MUST also emit trigger & stick keystrokes.
    XInputGamepad virt{};
    virt.left_trigger = 200U;
    virt.thumb_rx = 30000;
    input.SetVirtualState(1U, virt);
    bool saw_virt_lt = false;
    bool saw_virt_rstick = false;
    while (input.GetKeystroke(1U, xello::hid::xinput_flag_gamepad, &ks) == InputResult::kSuccess) {
      if (ks.virtual_key == xello::hid::xinput_vk_pad_ltrigger) {
        saw_virt_lt = true;
      }
      if (ks.virtual_key == xello::hid::xinput_vk_pad_rthumb_right) {
        saw_virt_rstick = true;
      }
    }
    CHECK(saw_virt_lt);
    CHECK(saw_virt_rstick);
    input.Shutdown();
  }

  // 4. [P2-HID-04] StartPlayer() failure recovery via MarkSendFailed() & OpenGuideButtonSettings
  //    guard when 0 controllers are connected.
  SECTION("StartPlayer failure rebuilds cleanly and OpenGuideButtonSettings requires controller") {
    GCDriverConfig gc_cfg{};
    gc_cfg.enable_haptics = true;
    gc_cfg.enable_guide_button_capture = false;
    GCInputDriver driver(gc_cfg);
    REQUIRE(driver.Initialize());

    if (driver.ConnectedCount() == 0U) {
      std::string err;
      CHECK_FALSE(driver.OpenGuideButtonSettings(&err));
      CHECK_FALSE(err.empty());
    }

    const std::int32_t slot = driver.AttachSyntheticSnapshotControllerForTesting();
    if (slot >= 0) {
      const auto u_slot = static_cast<std::uint32_t>(slot);
      REQUIRE(driver.AttachSyntheticHapticsForTesting(u_slot, /*dual_handle=*/false,
                                                      /*impulse_triggers=*/false));
      REQUIRE(driver.FailNextSyntheticStartPlayerForTesting(u_slot));

      // First vibration fails StartPlayer -> MarkSendFailed() sets needs_rebuild_ & clears
      // player_started_ so zero dynamic updates occur on the failed attempt.
      REQUIRE(driver.SetVibration(u_slot, XInputVibration{40000U, 0U}) == InputResult::kSuccess);
      const auto after_fail = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
      CHECK(after_fail.dynamic_updates == 0U);
      CHECK(after_fail.player_starts == 0U);

      // Subsequent vibration MUST rebuild the player, start it, and deliver the dynamic update!
      REQUIRE(driver.SetVibration(u_slot, XInputVibration{50000U, 0U}) == InputResult::kSuccess);
      const auto after_recover = driver.QuerySyntheticHapticsMetricsForTesting(u_slot);
      CHECK(after_recover.player_rebuilds > after_fail.player_rebuilds);
      CHECK(after_recover.player_starts >= 1U);
      CHECK(after_recover.dynamic_updates >= 1U);

      REQUIRE(driver.DetachSyntheticSnapshotControllerForTesting(u_slot));
    }
    driver.Shutdown();
  }
}

}  // namespace
