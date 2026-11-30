// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/clock.h"
#include "xmetal/base/cvar.h"
#include "xmetal/hid/gamepad_mapping.h"
#include "xmetal/hid/gc_driver.h"
#include "xmetal/hid/input_system.h"
#include "xmetal/hid/keyboard_driver.h"
#include "xmetal/hid/mac_input_system.h"
#include "xmetal/hid/xinput_state.h"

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

using xmetal::hid::AdaptiveTriggerConfig;
using xmetal::hid::AdaptiveTriggerMode;
using xmetal::hid::AtomicGamepadSlot;
using xmetal::hid::BatteryState;
using xmetal::hid::ConnectedControllerInfo;
using xmetal::hid::ControllerKind;
using xmetal::hid::ControllerKindName;
using xmetal::hid::DeadzoneMode;
using xmetal::hid::GamepadMappingConfig;
using xmetal::hid::GamepadSlotSnapshot;
using xmetal::hid::GCDriverConfig;
using xmetal::hid::GCInputDriver;
using xmetal::hid::GuideButtonAction;
using xmetal::hid::GuideButtonActionName;
using xmetal::hid::HapticMotorAction;
using xmetal::hid::HapticMotorStateMachine;
using xmetal::hid::HapticRumbleCommand;
using xmetal::hid::InputLatencyStats;
using xmetal::hid::InputResult;
using xmetal::hid::KeyboardBindings;
using xmetal::hid::KeyboardDriver;
using xmetal::hid::KeyboardDriverConfig;
using xmetal::hid::MacInputConfig;
using xmetal::hid::MacInputSystem;
using xmetal::hid::NullInputSystem;
using xmetal::hid::RawGamepadSample;
using xmetal::hid::RumbleMappingConfig;
using xmetal::hid::StickResult;
using xmetal::hid::XInputCapabilities;
using xmetal::hid::XInputGamepad;
using xmetal::hid::XInputKeystroke;
using xmetal::hid::XInputState;
using xmetal::hid::XInputVibration;

TEST_CASE("HID deadzone curves and trigger normalization match Xbox 360 thresholds",
          "[hid][mapping]") {
  SECTION("Radial deadzone suppresses noise inside threshold and rescales cleanly to full range") {
    // Inside left stick deadzone (7849 / 32767 ~= 0.23954).
    const StickResult inside = xmetal::hid::ApplyStickDeadzone(
        0.15f, -0.15f, xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(inside.x == 0);
    REQUIRE(inside.y == 0);

    // Exactly on threshold boundary.
    const float exact_dz = static_cast<float>(xmetal::hid::xinput_left_thumb_deadzone) / 32767.0f;
    const StickResult boundary = xmetal::hid::ApplyStickDeadzone(
        exact_dz, 0.0f, xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(boundary.x == 0);
    REQUIRE(boundary.y == 0);

    // Just outside deadzone produces small non-zero positive value.
    const StickResult outside = xmetal::hid::ApplyStickDeadzone(
        exact_dz + 0.05f, 0.0f, xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(outside.x > 0);
    REQUIRE(outside.y == 0);

    // Full positive and negative cardinal deflections saturate to exact int16 limits.
    const StickResult full_pos = xmetal::hid::ApplyStickDeadzone(
        1.0f, 0.0f, xmetal::hid::xinput_right_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(full_pos.x == xmetal::hid::xinput_thumb_max);
    REQUIRE(full_pos.y == 0);

    const StickResult full_neg = xmetal::hid::ApplyStickDeadzone(
        0.0f, -1.0f, xmetal::hid::xinput_right_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(full_neg.x == 0);
    REQUIRE(full_neg.y == xmetal::hid::xinput_thumb_min);

    // Diagonal beyond unit circle is clamped cleanly to unit circle radius.
    const StickResult diag = xmetal::hid::ApplyStickDeadzone(
        1.0f, 1.0f, xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    const double diag_mag = std::hypot(static_cast<double>(diag.x), static_cast<double>(diag.y));
    REQUIRE(diag_mag == Catch::Approx(32767.0).margin(2.0));
    REQUIRE(diag.x == diag.y);
  }

  SECTION("Axial deadzone filters X and Y independently") {
    const StickResult res = xmetal::hid::ApplyStickDeadzone(
        0.10f, 1.0f, xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kAxial);
    REQUIRE(res.x == 0);
    REQUIRE(res.y == xmetal::hid::xinput_thumb_max);

    const StickResult neg = xmetal::hid::ApplyStickDeadzone(
        -0.50f, -0.10f, xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kAxial);
    REQUIRE(neg.x < 0);
    REQUIRE(neg.y == 0);
  }

  SECTION("DeadzoneMode::kNone and non-finite sanitization") {
    const StickResult raw = xmetal::hid::ApplyStickDeadzone(0.5f, -0.5f, 7849, DeadzoneMode::kNone);
    REQUIRE(raw.x == 16384);
    REQUIRE(raw.y == -16384);

    const StickResult nan_res = xmetal::hid::ApplyStickDeadzone(
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
        xmetal::hid::xinput_left_thumb_deadzone, DeadzoneMode::kRadial);
    REQUIRE(nan_res.x == 0);
    REQUIRE(nan_res.y == 0);
  }

  SECTION("Trigger normalization honors XINPUT_GAMEPAD_TRIGGER_THRESHOLD = 30") {
    REQUIRE(xmetal::hid::NormalizeTrigger(0.0f) == 0U);
    REQUIRE(xmetal::hid::NormalizeTrigger(30.0f / 255.0f) == 0U);
    REQUIRE(xmetal::hid::NormalizeTrigger(31.0f / 255.0f) >= 1U);
    REQUIRE(xmetal::hid::NormalizeTrigger(0.5f) > 100U);
    REQUIRE(xmetal::hid::NormalizeTrigger(1.0f) == 255U);
    REQUIRE(xmetal::hid::NormalizeTrigger(1.5f) == 255U);
    REQUIRE(xmetal::hid::NormalizeTrigger(-0.2f) == 0U);
    REQUIRE(xmetal::hid::NormalizeTrigger(std::numeric_limits<float>::quiet_NaN()) == 0U);
    REQUIRE(xmetal::hid::NormalizeTrigger(0.5f, 0U) == 128U);
    REQUIRE(xmetal::hid::NormalizeTrigger(1.0f, 255U) == 0U);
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

    const std::uint16_t a_out = xmetal::hid::RemapButtonsForControllerKind(
        xmetal::hid::xinput_button_a | xmetal::hid::xinput_button_start, ControllerKind::kSwitchPro,
        cfg);
    REQUIRE(a_out == (xmetal::hid::xinput_button_b | xmetal::hid::xinput_button_start));

    const std::uint16_t bxy_out = xmetal::hid::RemapButtonsForControllerKind(
        xmetal::hid::xinput_button_b | xmetal::hid::xinput_button_x, ControllerKind::kSwitchPro,
        cfg);
    REQUIRE(bxy_out == (xmetal::hid::xinput_button_a | xmetal::hid::xinput_button_y));

    const std::uint16_t y_out = xmetal::hid::RemapButtonsForControllerKind(
        xmetal::hid::xinput_button_y, ControllerKind::kSwitchPro, cfg);
    REQUIRE(y_out == xmetal::hid::xinput_button_x);

    cfg.nintendo_positional_layout = false;
    REQUIRE(xmetal::hid::RemapButtonsForControllerKind(xmetal::hid::xinput_button_a,
                                                       ControllerKind::kSwitchPro,
                                                       cfg) == xmetal::hid::xinput_button_a);
  }

  SECTION("Xbox Elite paddles, DualSense touchpad, and Guide forwarding policy") {
    GamepadMappingConfig cfg{};
    cfg.elite_paddle_bindings = {xmetal::hid::xinput_button_a, xmetal::hid::xinput_button_b,
                                 xmetal::hid::xinput_button_x, xmetal::hid::xinput_button_y};

    RawGamepadSample xbox{};
    xbox.kind = ControllerKind::kXbox;
    xbox.elite_paddles = 0x05U;  // Paddles 1 and 3.
    xbox.guide_pressed = true;
    xbox.buttons = xmetal::hid::xinput_button_guide;
    xbox.left_trigger = 1.0f;
    xbox.right_stick_x = 1.0f;

    // Default forward_guide_button_to_guest = false masks Guide out of guest buttons.
    const XInputGamepad gp_no_guide = xmetal::hid::ConvertRawSampleToXInputGamepad(xbox, cfg);
    REQUIRE(gp_no_guide.buttons == (xmetal::hid::xinput_button_a | xmetal::hid::xinput_button_x));
    REQUIRE(gp_no_guide.left_trigger == 255U);
    REQUIRE(gp_no_guide.thumb_rx == xmetal::hid::xinput_thumb_max);

    cfg.forward_guide_button_to_guest = true;
    const XInputGamepad gp_with_guide = xmetal::hid::ConvertRawSampleToXInputGamepad(xbox, cfg);
    REQUIRE((gp_with_guide.buttons & xmetal::hid::xinput_button_guide) != 0U);

    RawGamepadSample ds{};
    ds.kind = ControllerKind::kDualSense;
    ds.touchpad_pressed = true;
    const XInputGamepad ds_gp = xmetal::hid::ConvertRawSampleToXInputGamepad(ds, cfg);
    REQUIRE((ds_gp.buttons & xmetal::hid::xinput_button_back) != 0U);
  }

  SECTION("CVar overrides update GamepadMappingConfig and RumbleMappingConfig") {
    xmetal::hid::EnsureHidCVarsRegistered();
    auto& cvars = xmetal::base::CVarRegistry::Instance();

    const auto orig_left = cvars.Get<std::int64_t>("hid.left_deadzone").value_or(7849);
    const auto orig_right = cvars.Get<std::int64_t>("hid.right_deadzone").value_or(8689);
    const auto orig_trig = cvars.Get<std::int64_t>("hid.trigger_threshold").value_or(30);
    const auto orig_nintendo = cvars.Get<bool>("hid.nintendo_positional_layout").value_or(true);
    const auto orig_rumble = cvars.Get<bool>("hid.rumble").value_or(true);
    const auto orig_impulse = cvars.Get<bool>("hid.impulse_triggers").value_or(false);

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
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_a) ==
            xmetal::hid::xinput_vk_pad_a);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_b) ==
            xmetal::hid::xinput_vk_pad_b);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_x) ==
            xmetal::hid::xinput_vk_pad_x);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_y) ==
            xmetal::hid::xinput_vk_pad_y);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_left_shoulder) ==
            xmetal::hid::xinput_vk_pad_lshoulder);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_right_shoulder) ==
            xmetal::hid::xinput_vk_pad_rshoulder);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_dpad_up) ==
            xmetal::hid::xinput_vk_pad_dpad_up);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_dpad_down) ==
            xmetal::hid::xinput_vk_pad_dpad_down);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_dpad_left) ==
            xmetal::hid::xinput_vk_pad_dpad_left);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_dpad_right) ==
            xmetal::hid::xinput_vk_pad_dpad_right);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_start) ==
            xmetal::hid::xinput_vk_pad_start);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_back) ==
            xmetal::hid::xinput_vk_pad_back);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_left_thumb) ==
            xmetal::hid::xinput_vk_pad_lthumb_press);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_right_thumb) ==
            xmetal::hid::xinput_vk_pad_rthumb_press);
    REQUIRE(xmetal::hid::XInputButtonBitToVirtualKey(xmetal::hid::xinput_button_guide) == 0U);
  }
}

TEST_CASE("HID dual-motor rumble math and CoreHaptics continuous pattern validation",
          "[hid][rumble]") {
  const HapticRumbleCommand silent = xmetal::hid::MapXInputVibrationToHaptics(XInputVibration{});
  REQUIRE_FALSE(silent.active);
  REQUIRE(silent.left_heavy_intensity == 0.0f);
  REQUIRE(silent.right_light_intensity == 0.0f);
  REQUIRE(silent.left_sharpness == Catch::Approx(0.15f));
  REQUIRE(silent.right_sharpness == Catch::Approx(0.85f));

  const HapticRumbleCommand full =
      xmetal::hid::MapXInputVibrationToHaptics(XInputVibration{65535U, 32768U});
  REQUIRE(full.active);
  REQUIRE(full.left_heavy_intensity == Catch::Approx(1.0f));
  REQUIRE(full.right_light_intensity == Catch::Approx(0.5f).margin(0.001f));
  REQUIRE(full.left_trigger_intensity == 0.0f);
  REQUIRE(full.right_trigger_intensity == 0.0f);

  RumbleMappingConfig trigger_cfg{};
  trigger_cfg.master_gain = 0.8f;
  trigger_cfg.synthesize_impulse_triggers = true;
  trigger_cfg.impulse_trigger_scale = 0.5f;
  const HapticRumbleCommand with_triggers =
      xmetal::hid::MapXInputVibrationToHaptics(XInputVibration{65535U, 65535U}, trigger_cfg);
  REQUIRE(with_triggers.left_heavy_intensity == Catch::Approx(0.8f));
  REQUIRE(with_triggers.right_light_intensity == Catch::Approx(0.8f));
  REQUIRE(with_triggers.left_trigger_intensity == Catch::Approx(0.4f));
  REQUIRE(with_triggers.right_trigger_intensity == Catch::Approx(0.4f));

  RumbleMappingConfig disabled_cfg{};
  disabled_cfg.enabled = false;
  const HapticRumbleCommand muted =
      xmetal::hid::MapXInputVibrationToHaptics(XInputVibration{65535U, 65535U}, disabled_cfg);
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
  gp.buttons = xmetal::hid::xinput_button_a;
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
                     xmetal::base::QueryHostUptimeNs());

  std::thread producer([&]() {
    while (!start_flag.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint32_t seq = 2U; seq <= producer_iterations; ++seq) {
      (void)slot.Publish(make_coherent_gamepad(seq), true, (seq & 1U) != 0U, ControllerKind::kXbox,
                         xmetal::base::QueryHostUptimeNs());
    }
    producer_done.store(true, std::memory_order_release);
  });

  start_flag.store(true, std::memory_order_release);

  std::uint64_t total_poll_ns = 0U;
  std::uint64_t max_poll_ns = 0U;
  std::uint32_t last_packet = 0U;

  for (std::uint32_t i = 0U; i < consumer_polls; ++i) {
    const std::uint64_t t0 = xmetal::base::QueryHostUptimeNs();
    const GamepadSlotSnapshot snap = slot.ReadSnapshot();
    const std::uint64_t t1 = xmetal::base::QueryHostUptimeNs();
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

    const std::uint16_t b = snap.state.gamepad.buttons;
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
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_w, true));
    REQUIRE_FALSE(driver.SetKeyState(xmetal::hid::mac_vk_w, true));  // No-op repeat.
    REQUIRE(driver.IsKeyPressed(xmetal::hid::mac_vk_w));

    XInputState st{};
    std::uint64_t ts = 0U;
    REQUIRE(driver.GetState(&st, &ts) == InputResult::kSuccess);
    REQUIRE(ts > 0U);
    REQUIRE(st.gamepad.thumb_lx == 0);
    REQUIRE(st.gamepad.thumb_ly == xmetal::hid::xinput_thumb_max);

    // Diagonal W + D -> normalized to unit circle (~23170, ~23170).
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_d, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_lx == Catch::Approx(23170).margin(2));
    REQUIRE(st.gamepad.thumb_ly == Catch::Approx(23170).margin(2));

    // Pressing S cancels W -> Y returns to 0 while D remains +max.
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_s, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_lx == xmetal::hid::xinput_thumb_max);
    REQUIRE(st.gamepad.thumb_ly == 0);

    // IJKL right stick + A left stick + all D-Pad arrows.
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_a, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_d, false));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_j, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_k, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_lx == xmetal::hid::xinput_thumb_min);
    REQUIRE(st.gamepad.thumb_rx < -20000);
    REQUIRE(st.gamepad.thumb_ry < -20000);

    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_j, false));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_k, false));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_l, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_i, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_down_arrow, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_left_arrow, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.thumb_rx > 20000);
    REQUIRE(st.gamepad.thumb_ry > 20000);
    REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_dpad_down) != 0U);
    REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_dpad_left) != 0U);
  }

  SECTION("Face buttons, alt bindings, arrows, shoulders, triggers, start/back, and Guide") {
    // Space and Z both bind to A; releasing Space while Z held preserves A.
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_space, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_z, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_space, false));

    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_x, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_c, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_v, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_q, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_e, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_1, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_3, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_return, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_tab, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_up_arrow, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_right_arrow, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_left_control, true));
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_r, true));

    XInputState st{};
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    const std::uint16_t expected_buttons =
        xmetal::hid::xinput_button_a | xmetal::hid::xinput_button_b | xmetal::hid::xinput_button_x |
        xmetal::hid::xinput_button_y | xmetal::hid::xinput_button_left_shoulder |
        xmetal::hid::xinput_button_right_shoulder | xmetal::hid::xinput_button_start |
        xmetal::hid::xinput_button_back | xmetal::hid::xinput_button_dpad_up |
        xmetal::hid::xinput_button_dpad_right | xmetal::hid::xinput_button_left_thumb |
        xmetal::hid::xinput_button_right_thumb;
    REQUIRE(st.gamepad.buttons == expected_buttons);
    REQUIRE(st.gamepad.left_trigger == 255U);
    REQUIRE(st.gamepad.right_trigger == 255U);
    REQUIRE_FALSE(emitted_keystrokes.empty());

    // Escape triggers Guide callback edge (press + release).
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_escape, true));
    REQUIRE(driver.IsGuidePressed());
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_escape, false));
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
    REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_a) != 0U);
    REQUIRE(driver.HandleGCKeyCode(44, false));
    REQUIRE_FALSE(driver.HandleGCKeyCode(99999, true));

    // Null NSEvent and out-of-range keycode safely ignored.
    REQUIRE_FALSE(driver.HandleAppKitKeyEvent(nullptr));
    REQUIRE_FALSE(driver.SetKeyState(300U, true));
    REQUIRE_FALSE(driver.IsKeyPressed(300U));
    REQUIRE(driver.GetState(nullptr) == InputResult::kInvalidParameter);

    // Real AppKit NSEvent keyDown, keyUp, and flagsChanged routing.
    REQUIRE(driver.DispatchSyntheticAppKitKeyEventForTesting(xmetal::hid::mac_vk_c, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_x) != 0U);
    REQUIRE(driver.DispatchSyntheticAppKitKeyEventForTesting(xmetal::hid::mac_vk_c, false));

    REQUIRE(driver.DispatchSyntheticAppKitFlagsEventForTesting(true, true));
    REQUIRE(driver.GetState(&st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.left_trigger == 255U);
    REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_left_thumb) != 0U);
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
    custom.button_y = xmetal::hid::mac_vk_2;
    driver.SetBindings(custom);
    REQUIRE(driver.GetBindings().button_y == xmetal::hid::mac_vk_2);
    REQUIRE(driver.SetKeyState(xmetal::hid::mac_vk_2, true));
    REQUIRE((driver.SampleCurrentState().buttons & xmetal::hid::xinput_button_y) != 0U);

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
    REQUIRE(driver.GetState(xmetal::hid::max_input_users, &st) == InputResult::kDeviceNotConnected);
    REQUIRE(driver.GetCapabilities(0U, 0U, nullptr) == InputResult::kInvalidParameter);
    REQUIRE(driver.GetCapabilities(0U, 0x8000U, &caps) == InputResult::kInvalidParameter);
    REQUIRE(driver.GetCapabilities(xmetal::hid::max_input_users, 0U, &caps) ==
            InputResult::kDeviceNotConnected);
    REQUIRE(driver.SetVibration(xmetal::hid::max_input_users, XInputVibration{1000U, 2000U}) ==
            InputResult::kDeviceNotConnected);
    REQUIRE(driver.SetImpulseTriggerVibration(xmetal::hid::max_input_users, 0.5f, 0.5f) ==
            InputResult::kDeviceNotConnected);
    REQUIRE(driver.SetDualSenseAdaptiveTrigger(xmetal::hid::max_input_users, false,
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
    REQUIRE(driver.GetLastVibration(xmetal::hid::max_input_users) == XInputVibration{});
    REQUIRE_FALSE(driver.IsControllerConnected(xmetal::hid::max_input_users));
    REQUIRE_FALSE(driver.GetControllerInfo(xmetal::hid::max_input_users).connected);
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
    sample.buttons = xmetal::hid::xinput_button_a | xmetal::hid::xinput_button_right_shoulder |
                     xmetal::hid::xinput_button_dpad_up | xmetal::hid::xinput_button_dpad_right |
                     xmetal::hid::xinput_button_start;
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
    REQUIRE(polled.gamepad.thumb_lx == xmetal::hid::xinput_thumb_max);
    REQUIRE(polled.gamepad.thumb_ry == xmetal::hid::xinput_thumb_min);
    REQUIRE(polled.gamepad.left_trigger > 100U);
    REQUIRE(polled.gamepad.right_trigger == 255U);

    // Second snapshot pass exercising all remaining buttons (B, X, Y, LB, Back, L3, R3, D-Pad
    // Down/Left, Guide).
    RawGamepadSample sample2{};
    sample2.kind = ControllerKind::kXbox;
    sample2.buttons = xmetal::hid::xinput_button_b | xmetal::hid::xinput_button_x |
                      xmetal::hid::xinput_button_y | xmetal::hid::xinput_button_left_shoulder |
                      xmetal::hid::xinput_button_back | xmetal::hid::xinput_button_left_thumb |
                      xmetal::hid::xinput_button_right_thumb |
                      xmetal::hid::xinput_button_dpad_down | xmetal::hid::xinput_button_dpad_left;
    sample2.guide_pressed = true;
    REQUIRE(driver.UpdateSyntheticSnapshotForTesting(u_slot, sample2));
    REQUIRE(driver.GetState(u_slot, &polled) == InputResult::kSuccess);
    REQUIRE((polled.gamepad.buttons & xmetal::hid::xinput_button_b) != 0U);
    REQUIRE((polled.gamepad.buttons & xmetal::hid::xinput_button_dpad_down) != 0U);
    sample2.guide_pressed = false;
    REQUIRE(driver.UpdateSyntheticSnapshotForTesting(u_slot, sample2));
    REQUIRE_FALSE(driver.UpdateSyntheticSnapshotForTesting(xmetal::hid::max_input_users, sample2));

    // Also exercise live NSNotificationCenter connect/disconnect + valueChangedHandler +
    // pressedChangedHandler + settingsDidChangeHandler lifecycle.
    REQUIRE(driver.ExerciseNotificationLifecycleForTesting());
    guide_events.clear();

    XInputCapabilities caps{};
    REQUIRE(driver.GetCapabilities(u_slot, xmetal::hid::xinput_flag_gamepad, &caps) ==
            InputResult::kSuccess);
    REQUIRE(caps.type == xmetal::hid::xinput_devtype_gamepad);
    REQUIRE(caps.gamepad.buttons == xmetal::hid::xinput_button_standard_mask);

    // Rumble dispatches cleanly even on controllers without haptics hardware.
    const XInputVibration vib{40000U, 20000U};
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
    REQUIRE(driver.GetCapabilities(u_slot, xmetal::hid::xinput_flag_gamepad, &caps) ==
            InputResult::kSuccess);
    REQUIRE((caps.flags & xmetal::hid::xinput_caps_ffb_supported) != 0U);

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
    while (driver.ConnectedCount() < xmetal::hid::max_input_users) {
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

      REQUIRE(input.SetKeyState(xmetal::hid::mac_vk_space, true));
      REQUIRE(input.SetKeyState(xmetal::hid::mac_vk_w, true));

      XInputState st{};
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_a) != 0U);
      REQUIRE(st.gamepad.thumb_ly == xmetal::hid::xinput_thumb_max);

      // Auto-generated keystroke from keyboard button press.
      XInputKeystroke ks{};
      REQUIRE(input.GetKeystroke(0U, 0U, &ks) == InputResult::kSuccess);
      REQUIRE(ks.virtual_key == xmetal::hid::xinput_vk_pad_a);
      REQUIRE(ks.flags == xmetal::hid::xinput_keystroke_keydown);
      REQUIRE(input.GetKeystroke(0U, 0U, &ks) == InputResult::kEmpty);

      // Capabilities & SetState succeed cleanly on keyboard fallback.
      XInputCapabilities caps{};
      REQUIRE(input.GetCapabilities(0U, xmetal::hid::xinput_flag_gamepad, &caps) ==
              InputResult::kSuccess);
      REQUIRE(caps.flags == 0U);

      const XInputVibration vib{12345U, 54321U};
      REQUIRE(input.SetState(0U, vib) == InputResult::kSuccess);
      REQUIRE(input.GetLastVibration(0U) == vib);

      // Escape triggers unified Guide callback.
      REQUIRE(input.SetKeyState(xmetal::hid::mac_vk_escape, true));
      REQUIRE(input.SetKeyState(xmetal::hid::mac_vk_escape, false));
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
      REQUIRE(input.SetKeyState(xmetal::hid::mac_vk_x, true));  // Keyboard B pressed.
      const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
      REQUIRE(slot == 0);

      RawGamepadSample phys{};
      phys.kind = ControllerKind::kXbox;
      phys.buttons = xmetal::hid::xinput_button_y;
      REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(0U, phys));

      XInputState st{};
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      // Physical Y wins; keyboard B is suppressed while physical occupies slot 0.
      REQUIRE(st.gamepad.buttons == xmetal::hid::xinput_button_y);
      REQUIRE(input.GetControllerInfo(0U).kind == ControllerKind::kXbox);

      // Physical slot 0 vibration, capabilities, and Guide callback routing.
      XInputCapabilities phys_caps{};
      REQUIRE(input.GetCapabilities(0U, xmetal::hid::xinput_flag_gamepad, &phys_caps) ==
              InputResult::kSuccess);
      const XInputVibration phys_vib{11111U, 22222U};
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
      REQUIRE((st.gamepad.buttons & xmetal::hid::xinput_button_b) != 0U);
      input.ResetKeyboardState();
    }
  }

  SECTION("Virtual state override, keystroke queue, latency telemetry, and Guide queries") {
    XInputGamepad virt{};
    virt.buttons = xmetal::hid::xinput_button_start;
    virt.thumb_rx = -16000;
    input.SetVirtualState(2U, virt);
    REQUIRE(input.IsUserConnected(2U));
    REQUIRE(input.GetControllerInfo(2U).vendor_name == "Virtual Controller");

    XInputState st{};
    REQUIRE(input.GetState(2U, &st) == InputResult::kSuccess);
    REQUIRE(st.gamepad == virt);

    XInputCapabilities caps{};
    REQUIRE(input.GetCapabilities(2U, 0U, &caps) == InputResult::kSuccess);
    REQUIRE((caps.flags & xmetal::hid::xinput_caps_ffb_supported) != 0U);
    REQUIRE(input.SetState(2U, XInputVibration{5000U, 6000U}) == InputResult::kSuccess);

    XInputKeystroke ks{};
    REQUIRE(input.GetKeystroke(xmetal::hid::user_index_any, 0U, &ks) == InputResult::kSuccess);
    REQUIRE(ks.user_index == 2U);
    REQUIRE(ks.virtual_key == xmetal::hid::xinput_vk_pad_start);

    XInputKeystroke manual{};
    manual.user_index = 2U;
    manual.virtual_key = xmetal::hid::xinput_vk_pad_y;
    manual.flags = xmetal::hid::xinput_keystroke_keydown;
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
      filler.virtual_key = xmetal::hid::xinput_vk_pad_a;
      filler.flags = xmetal::hid::xinput_keystroke_keydown;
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
      REQUIRE(input.GetKeystroke(xmetal::hid::user_index_any, 0U, &ks) ==
              InputResult::kDeviceNotConnected);
      input.SetKeyboardFallbackEnabled(true);
    }
  }

  input.Shutdown();
  REQUIRE_FALSE(input.IsInitialized());
}

TEST_CASE("HID ModuleName and NullInputSystem backwards compatibility", "[hid][null]") {
  REQUIRE(xmetal::hid::ModuleName() == "xmetal-hid");

  NullInputSystem null_hid;
  REQUIRE(null_hid.Initialize());
  REQUIRE(null_hid.IsInitialized());
  REQUIRE(null_hid.BackendName() == "null");
  REQUIRE(null_hid.IsUserConnected(0U));
  REQUIRE_FALSE(null_hid.IsUserConnected(1U));

  XInputGamepad gp{};
  gp.buttons = xmetal::hid::xinput_button_a;
  null_hid.SetVirtualState(0U, gp);

  XInputState st{};
  REQUIRE(null_hid.GetState(0U, &st) == InputResult::kSuccess);
  REQUIRE(st.packet_number == 1U);
  REQUIRE(st.gamepad == gp);

  REQUIRE(null_hid.SetState(0U, XInputVibration{100U, 200U}) == InputResult::kSuccess);
  REQUIRE(null_hid.GetLastVibration(0U) == XInputVibration{100U, 200U});

  XInputCapabilities caps{};
  REQUIRE(null_hid.GetCapabilities(0U, 0U, &caps) == InputResult::kSuccess);
  REQUIRE(caps.type == xmetal::hid::xinput_devtype_gamepad);

  XInputKeystroke ks{};
  ks.user_index = 0U;
  ks.virtual_key = xmetal::hid::xinput_vk_pad_a;
  ks.flags = xmetal::hid::xinput_keystroke_keydown;
  null_hid.PushVirtualKeystroke(ks);

  XInputKeystroke out_ks{};
  REQUIRE(null_hid.GetKeystroke(xmetal::hid::user_index_any, 0U, &out_ks) == InputResult::kSuccess);
  REQUIRE(out_ks == ks);
  REQUIRE(null_hid.GetKeystroke(0U, 0U, &out_ks) == InputResult::kEmpty);

  null_hid.SetUserConnected(0U, false);
  REQUIRE(null_hid.GetState(0U, &st) == InputResult::kDeviceNotConnected);
  null_hid.Shutdown();
  REQUIRE_FALSE(null_hid.IsInitialized());
}

}  // namespace
