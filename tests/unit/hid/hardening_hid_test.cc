// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Foundation Hardening Track 2 regression tests (hid):
//   - CRIT-21: shared_ptr<Impl>/weak_ptr<Impl> lifetime safety, ARC mutex guards,
//              nil haptics_queue safety, repeated Initialize/Shutdown churn.
//   - HIGH-15: consistent virtual_override_active > gc_driver > keyboard_driver precedence
//              across GetState, SetState, GetCapabilities, GetControllerInfo, GetLastVibration.
//   - HIGH-16: per-slot haptics locking, handler_queue dispatch_sync self-deadlock avoidance
//              when Shutdown() is called from inside a guide callback, weak_ptr keyboard callbacks.

#include "xello/hid/gc_driver.h"
#include "xello/hid/keyboard_driver.h"
#include "xello/hid/mac_input_system.h"

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace {

using xello::hid::ControllerKind;
using xello::hid::GCDriverConfig;
using xello::hid::GCInputDriver;
using xello::hid::InputResult;
using xello::hid::KeyboardDriver;
using xello::hid::KeyboardDriverConfig;
using xello::hid::MacInputConfig;
using xello::hid::MacInputSystem;
using xello::hid::RawGamepadSample;
using xello::hid::XInputCapabilities;
using xello::hid::XInputGamepad;
using xello::hid::XInputKeystroke;
using xello::hid::XInputState;
using xello::hid::XInputVibration;

TEST_CASE("MacInputSystem enforces virtual > gc_driver > keyboard precedence across all 5 APIs",
          "[hid][hardening][high15]") {
  MacInputConfig cfg{};
  cfg.apply_cvar_overrides = false;
  cfg.keyboard_enabled = true;
  cfg.gc_config.monitor_background_events = false;
  cfg.gc_config.enable_haptics = true;
  cfg.keyboard_config.enabled = true;
  cfg.keyboard_config.install_appkit_monitor = false;
  cfg.keyboard_config.enable_gc_keyboard = false;

  MacInputSystem input(cfg);
  REQUIRE(input.Initialize());

  const bool has_real_slot0 = input.gc_driver().IsControllerConnected(0U);

  SECTION("Virtual override beats keyboard fallback on slot 0 without clobbering fallback state") {
    if (!has_real_slot0) {
      REQUIRE(input.SetKeyState(xello::hid::mac_vk_x, true));  // Keyboard B pressed.

      const XInputVibration kb_vib{.left_motor_speed = 1234U, .right_motor_speed = 5678U};
      REQUIRE(input.SetState(0U, kb_vib) == InputResult::kSuccess);
      REQUIRE(input.GetLastVibration(0U) == kb_vib);
      REQUIRE(input.GetControllerInfo(0U).kind == ControllerKind::kKeyboard);

      XInputCapabilities kb_caps{};
      REQUIRE(input.GetCapabilities(0U, xello::hid::xinput_flag_gamepad, &kb_caps) ==
              InputResult::kSuccess);
      REQUIRE(kb_caps.flags == 0U);

      XInputGamepad virt_gp{};
      virt_gp.buttons = xello::hid::xinput_button_a;
      virt_gp.thumb_lx = 20000;
      input.SetVirtualState(0U, virt_gp);

      XInputState st{};
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      REQUIRE(st.gamepad == virt_gp);

      const auto virt_info = input.GetControllerInfo(0U);
      REQUIRE(virt_info.connected);
      REQUIRE(virt_info.vendor_name == "Virtual Controller");
      REQUIRE(virt_info.product_category == "Virtual");

      XInputCapabilities virt_caps{};
      REQUIRE(input.GetCapabilities(0U, xello::hid::xinput_flag_gamepad, &virt_caps) ==
              InputResult::kSuccess);
      REQUIRE((virt_caps.flags & xello::hid::xinput_caps_ffb_supported) != 0U);
      REQUIRE(virt_caps.vibration.left_motor_speed == 0xFF00U);

      const XInputVibration virt_vib{.left_motor_speed = 44444U, .right_motor_speed = 55555U};
      REQUIRE(input.SetState(0U, virt_vib) == InputResult::kSuccess);
      REQUIRE(input.GetLastVibration(0U) == virt_vib);

      // Clearing virtual override restores keyboard fallback and its vibration state cleanly.
      input.ClearVirtualState(0U);
      REQUIRE(input.GetControllerInfo(0U).kind == ControllerKind::kKeyboard);
      REQUIRE(input.GetLastVibration(0U) == kb_vib);
      REQUIRE(input.GetState(0U, &st) == InputResult::kSuccess);
      REQUIRE((st.gamepad.buttons & xello::hid::xinput_button_b) != 0U);

      input.ResetKeyboardState();
    }
  }

  SECTION("Virtual override beats physical GCController on the same slot across all 5 methods") {
    const std::int32_t attached = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(attached >= 0);
    const auto slot = static_cast<std::uint32_t>(attached);

    RawGamepadSample phys_sample{};
    phys_sample.kind = ControllerKind::kDualSense;
    phys_sample.buttons = xello::hid::xinput_button_y;
    REQUIRE(input.gc_driver().UpdateSyntheticSnapshotForTesting(slot, phys_sample));

    // Confirm physical controller is active before virtual override (no haptics attached yet).
    REQUIRE(input.GetControllerInfo(slot).kind == ControllerKind::kDualSense);
    XInputCapabilities phys_caps{};
    REQUIRE(input.GetCapabilities(slot, xello::hid::xinput_flag_gamepad, &phys_caps) ==
            InputResult::kSuccess);
    REQUIRE(phys_caps.flags == 0U);

    const XInputVibration phys_vib{.left_motor_speed = 11111U, .right_motor_speed = 22222U};
    REQUIRE(input.SetState(slot, phys_vib) == InputResult::kSuccess);
    REQUIRE(input.GetLastVibration(slot) == phys_vib);
    REQUIRE(input.gc_driver().GetLastVibration(slot) == phys_vib);

    // Activate virtual override on the exact same slot occupied by the physical controller.
    XInputGamepad virt_gp{};
    virt_gp.buttons = xello::hid::xinput_button_start | xello::hid::xinput_button_x;
    virt_gp.left_trigger = 200U;
    input.SetVirtualState(slot, virt_gp);

    // 1. GetState -> virtual wins.
    XInputState st{};
    REQUIRE(input.GetState(slot, &st) == InputResult::kSuccess);
    REQUIRE(st.gamepad == virt_gp);

    // 2. GetControllerInfo -> virtual wins over physical DualSense.
    const auto info = input.GetControllerInfo(slot);
    REQUIRE(info.connected);
    REQUIRE(info.kind == ControllerKind::kXbox);
    REQUIRE(info.vendor_name == "Virtual Controller");
    REQUIRE(info.product_category == "Virtual");

    // 3. GetCapabilities -> virtual FFB capabilities win over non-haptics physical snapshot.
    XInputCapabilities virt_caps{};
    REQUIRE(input.GetCapabilities(slot, xello::hid::xinput_flag_gamepad, &virt_caps) ==
            InputResult::kSuccess);
    REQUIRE((virt_caps.flags & xello::hid::xinput_caps_ffb_supported) != 0U);
    REQUIRE(virt_caps.vibration.left_motor_speed == 0xFF00U);
    REQUIRE(virt_caps.vibration.right_motor_speed == 0xFF00U);

    // 4 & 5. SetState + GetLastVibration -> virtual wins; physical gc_driver is NOT mutated.
    REQUIRE(input.gc_driver().AttachSyntheticHapticsForTesting(slot, true, false));
    const XInputVibration virt_vib{.left_motor_speed = 60000U, .right_motor_speed = 30000U};
    REQUIRE(input.SetState(slot, virt_vib) == InputResult::kSuccess);
    REQUIRE(input.GetLastVibration(slot) == virt_vib);
    REQUIRE(input.gc_driver().GetLastVibration(slot) == phys_vib);
    const auto hmetrics = input.gc_driver().QuerySyntheticHapticsMetricsForTesting(slot);
    REQUIRE(hmetrics.dynamic_updates == 0U);

    // Clear virtual override -> all 5 APIs revert cleanly to physical gc_driver.
    input.ClearVirtualState(slot);

    REQUIRE(input.GetState(slot, &st) == InputResult::kSuccess);
    REQUIRE(st.gamepad.buttons == xello::hid::xinput_button_y);
    REQUIRE(input.GetControllerInfo(slot).kind == ControllerKind::kDualSense);
    REQUIRE(input.GetLastVibration(slot) == phys_vib);

    XInputCapabilities restored_caps{};
    REQUIRE(input.GetCapabilities(slot, xello::hid::xinput_flag_gamepad, &restored_caps) ==
            InputResult::kSuccess);
    REQUIRE((restored_caps.flags & xello::hid::xinput_caps_ffb_supported) != 0U);

    const XInputVibration phys_vib2{.left_motor_speed = 25000U, .right_motor_speed = 15000U};
    REQUIRE(input.SetState(slot, phys_vib2) == InputResult::kSuccess);
    REQUIRE(input.GetLastVibration(slot) == phys_vib2);
    REQUIRE(input.gc_driver().GetLastVibration(slot) == phys_vib2);
    REQUIRE(input.gc_driver().QuerySyntheticHapticsMetricsForTesting(slot).dynamic_updates > 0U);

    REQUIRE(input.gc_driver().DetachSyntheticSnapshotControllerForTesting(slot));
  }

  input.Shutdown();
}

TEST_CASE("HID drivers survive repeated construct/destroy and Initialize/Shutdown churn",
          "[hid][hardening][crit21]") {
  SECTION("Repeated GCInputDriver construct, init, notification lifecycle, shutdown, destroy") {
    for (int iter = 0; iter < 15; ++iter) {
      GCDriverConfig cfg{};
      cfg.monitor_background_events = false;
      cfg.enable_haptics = true;
      GCInputDriver driver(cfg);

      // Re-initialize twice on the same instance to exercise clean teardown + re-init.
      for (int cycle = 0; cycle < 2; ++cycle) {
        REQUIRE(driver.Initialize());
        REQUIRE(driver.IsInitialized());
        REQUIRE(driver.ExerciseNotificationLifecycleForTesting());

        const std::int32_t slot = driver.AttachSyntheticSnapshotControllerForTesting();
        if (slot >= 0) {
          const auto u = static_cast<std::uint32_t>(slot);
          REQUIRE(driver.AttachSyntheticHapticsForTesting(u, true, true));
          REQUIRE(driver.SetVibration(u, XInputVibration{.left_motor_speed = 32000U,
                                                         .right_motor_speed = 16000U}) ==
                  InputResult::kSuccess);
          REQUIRE(driver.SetImpulseTriggerVibration(u, 0.5f, 0.25f) == InputResult::kSuccess);
          (void)driver.QueryGuideButtonSetting();
        }
        driver.Shutdown();
        driver.Shutdown();  // Idempotent after shutdown.
        REQUIRE_FALSE(driver.IsInitialized());
      }
    }
  }

  SECTION("Repeated KeyboardDriver construct, init, key events, shutdown, destroy") {
    for (int iter = 0; iter < 15; ++iter) {
      KeyboardDriverConfig cfg{};
      cfg.enabled = true;
      cfg.install_appkit_monitor = (iter % 2 == 0);
      cfg.enable_gc_keyboard = true;
      KeyboardDriver driver(cfg);

      for (int cycle = 0; cycle < 2; ++cycle) {
        REQUIRE(driver.Initialize());
        REQUIRE(driver.IsInitialized());
        REQUIRE(driver.SetKeyState(xello::hid::mac_vk_space, true));
        REQUIRE(driver.SetKeyState(xello::hid::mac_vk_space, false));
        driver.Shutdown();
        driver.Shutdown();
        REQUIRE_FALSE(driver.IsInitialized());
      }
    }
  }

  SECTION("Repeated MacInputSystem construct/destroy and concurrent API vs Shutdown churn") {
    for (int iter = 0; iter < 10; ++iter) {
      MacInputConfig cfg{};
      cfg.apply_cvar_overrides = false;
      cfg.keyboard_enabled = true;
      cfg.gc_config.monitor_background_events = false;
      cfg.gc_config.enable_haptics = true;
      cfg.keyboard_config.install_appkit_monitor = false;
      cfg.keyboard_config.enable_gc_keyboard = true;

      MacInputSystem input(cfg);
      REQUIRE(input.Initialize());

      const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
      const auto u = slot >= 0 ? static_cast<std::uint32_t>(slot) : 0U;
      if (slot >= 0) {
        (void)input.gc_driver().AttachSyntheticHapticsForTesting(u, true, true);
      }

      std::atomic<bool> stop{false};
      std::thread rumble_worker([&]() {
        std::uint16_t speed = 1000U;
        while (!stop.load(std::memory_order_acquire)) {
          (void)input.gc_driver().SetVibration(
              u, XInputVibration{.left_motor_speed = speed, .right_motor_speed = speed});
          (void)input.gc_driver().SetImpulseTriggerVibration(u, 0.4f, 0.6f);
          (void)input.gc_driver().GetControllerInfo(u);
          (void)input.QueryGuideButtonSetting();
          speed = static_cast<std::uint16_t>(speed + 100U);
        }
      });

      std::thread key_worker([&]() {
        bool down = true;
        while (!stop.load(std::memory_order_acquire)) {
          (void)input.SetKeyState(xello::hid::mac_vk_w, down);
          (void)input.SetKeyState(xello::hid::mac_vk_escape, down);
          XInputState st{};
          (void)input.GetState(0U, &st);
          down = !down;
        }
      });

      // Race Shutdown() + re-Initialize() + Shutdown() against concurrent workers.
      input.Shutdown();
      REQUIRE(input.Initialize());
      input.Shutdown();

      stop.store(true, std::memory_order_release);
      rumble_worker.join();
      key_worker.join();
      REQUIRE_FALSE(input.IsInitialized());
    }
  }
}

TEST_CASE("GCInputDriver and MacInputSystem Shutdown() from guide callback on handler_queue",
          "[hid][hardening][high16]") {
  SECTION(
      "GCInputDriver::Shutdown() invoked inside guide callback on handler_queue does not "
      "deadlock") {
    GCDriverConfig cfg{};
    cfg.monitor_background_events = false;
    cfg.enable_haptics = true;
    GCInputDriver driver(cfg);
    REQUIRE(driver.Initialize());

    const std::int32_t slot = driver.AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(slot >= 0);
    const auto u = static_cast<std::uint32_t>(slot);

    std::atomic<bool> callback_ran{false};
    driver.SetGuideButtonCallback([&](std::uint32_t user_index, bool pressed) {
      if (user_index == u && pressed) {
        callback_ran.store(true, std::memory_order_release);
        driver.Shutdown();
      }
    });

    REQUIRE(driver.DispatchGuideButtonOnHandlerQueueForTesting(u, true));
    REQUIRE(callback_ran.load(std::memory_order_acquire));
    REQUIRE_FALSE(driver.IsInitialized());
  }

  SECTION(
      "Destroying GCInputDriver inside guide callback on handler_queue does not UAF or "
      "deadlock") {
    GCDriverConfig cfg{};
    cfg.monitor_background_events = false;
    cfg.enable_haptics = true;
    auto driver = std::make_unique<GCInputDriver>(cfg);
    REQUIRE(driver->Initialize());

    const std::int32_t slot = driver->AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(slot >= 0);
    const auto u = static_cast<std::uint32_t>(slot);

    std::atomic<bool> destroyed_in_cb{false};
    driver->SetGuideButtonCallback([&](std::uint32_t user_index, bool pressed) {
      if (user_index == u && pressed) {
        driver.reset();
        destroyed_in_cb.store(true, std::memory_order_release);
      }
    });

    REQUIRE(driver->DispatchGuideButtonOnHandlerQueueForTesting(u, true));
    REQUIRE(destroyed_in_cb.load(std::memory_order_acquire));
    REQUIRE(driver == nullptr);
  }

  SECTION(
      "MacInputSystem::Shutdown() invoked inside guide callback on handler_queue does not "
      "deadlock") {
    MacInputConfig cfg{};
    cfg.apply_cvar_overrides = false;
    cfg.keyboard_enabled = true;
    cfg.gc_config.monitor_background_events = false;
    cfg.keyboard_config.install_appkit_monitor = false;
    cfg.keyboard_config.enable_gc_keyboard = false;

    MacInputSystem input(cfg);
    REQUIRE(input.Initialize());

    const std::int32_t slot = input.gc_driver().AttachSyntheticSnapshotControllerForTesting();
    REQUIRE(slot >= 0);
    const auto u = static_cast<std::uint32_t>(slot);

    std::atomic<bool> callback_ran{false};
    input.SetGuideButtonCallback([&](std::uint32_t user_index, bool pressed) {
      if (user_index == u && pressed) {
        callback_ran.store(true, std::memory_order_release);
        input.Shutdown();
      }
    });

    REQUIRE(input.gc_driver().DispatchGuideButtonOnHandlerQueueForTesting(u, true));
    REQUIRE(callback_ran.load(std::memory_order_acquire));
    REQUIRE_FALSE(input.IsInitialized());
    REQUIRE_FALSE(input.gc_driver().IsInitialized());
    REQUIRE_FALSE(input.keyboard_driver().IsInitialized());
  }
}

}  // namespace
