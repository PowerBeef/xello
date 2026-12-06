// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/hid/mac_input_system.h"

#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace xello::hid {

namespace {

constexpr std::size_t max_queued_keystrokes = 128U;

void UpdateAtomicMax(std::atomic<std::uint64_t>& target, std::uint64_t candidate) noexcept {
  std::uint64_t current = target.load(std::memory_order_relaxed);
  while (candidate > current &&
         !target.compare_exchange_weak(current, candidate, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
  }
}

}  // namespace

struct MacInputSystem::Impl {
  MacInputConfig config{};
  std::atomic<bool> initialized{false};
  std::atomic<bool> keyboard_fallback_enabled{true};

  GCInputDriver gc_driver;
  KeyboardDriver keyboard_driver;

  // Optional scripted/test virtual override slots (activated via IInputSystem::SetVirtualState).
  std::array<std::atomic<bool>, max_input_users> virtual_override_active{};
  std::array<AtomicGamepadSlot, max_input_users> virtual_slots{};

  mutable std::mutex state_mutex;
  std::array<KeystrokeSynthesizer, max_input_users> virtual_keystroke_synth{};
  KeystrokeRepeatConfig repeat_config{};
  std::array<XInputVibration, max_input_users> virtual_last_vibration{};
  std::array<XInputVibration, max_input_users> fallback_last_vibration{};
  GuideButtonCallback guide_callback;
  ControllerConnectionCallback connection_callback;
  std::deque<XInputKeystroke> keystroke_queue;

  // Lock-free synchronous poll latency telemetry.
  std::atomic<std::uint64_t> total_polls{0U};
  std::atomic<std::uint64_t> total_poll_duration_ns{0U};
  std::atomic<std::uint64_t> last_poll_duration_ns{0U};
  std::atomic<std::uint64_t> max_poll_duration_ns{0U};
  std::atomic<std::uint64_t> last_event_to_poll_latency_ns{0U};

  explicit Impl(MacInputConfig cfg)
      : config(cfg), gc_driver(cfg.gc_config), keyboard_driver(cfg.keyboard_config) {
    keyboard_fallback_enabled.store(cfg.keyboard_enabled && cfg.keyboard_config.enabled,
                                    std::memory_order_release);
    for (auto& active : virtual_override_active) {
      active.store(false, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] bool IsSlotServedByKeyboard(std::uint32_t user_index) const noexcept {
    return user_index == 0U && keyboard_fallback_enabled.load(std::memory_order_acquire) &&
           keyboard_driver.IsEnabled() && !gc_driver.IsControllerConnected(0U) &&
           !virtual_override_active[0U].load(std::memory_order_acquire);
  }

  void EnqueueKeystrokeLocked(const XInputKeystroke& ks) {
    if (keystroke_queue.size() >= max_queued_keystrokes) {
      keystroke_queue.pop_front();
    }
    keystroke_queue.push_back(ks);
  }

  void EnqueueKeystroke(const XInputKeystroke& ks) {
    std::scoped_lock lock(state_mutex);
    EnqueueKeystrokeLocked(ks);
  }

  void PurgeQueuedKeystrokesForUserLocked(std::uint32_t user_index) {
    for (auto it = keystroke_queue.begin(); it != keystroke_queue.end();) {
      if (it->user_index == user_index) {
        it = keystroke_queue.erase(it);
      } else {
        ++it;
      }
    }
  }

  void DispatchGuideButton(std::uint32_t user_index, bool pressed) {
    GuideButtonCallback cb;
    {
      std::scoped_lock lock(state_mutex);
      cb = guide_callback;
    }
    if (cb) {
      cb(user_index, pressed);
    }
  }

  void HandleConnectionEvent(std::uint32_t user_index, bool connected,
                             const ConnectedControllerInfo& info) {
    ControllerConnectionCallback cb;
    {
      std::scoped_lock lock(state_mutex);
      if (!connected && user_index < max_input_users &&
          !virtual_override_active[user_index].load(std::memory_order_acquire)) {
        PurgeQueuedKeystrokesForUserLocked(user_index);
      }
      cb = connection_callback;
    }
    if (cb) {
      cb(user_index, connected, info);
    }
  }
};

MacInputSystem::MacInputSystem(MacInputConfig config) : impl_(std::make_shared<Impl>(config)) {}

MacInputSystem::~MacInputSystem() {
  try {
    Shutdown();
  } catch (const std::exception& err) {
    (void)std::fputs("MacInputSystem::~MacInputSystem suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("MacInputSystem::~MacInputSystem suppressed unknown exception\n", stderr);
  }
}

bool MacInputSystem::Initialize() {
  if (impl_->initialized.exchange(true, std::memory_order_acq_rel)) {
    return true;
  }

  EnsureHidCVarsRegistered();

  if (impl_->config.apply_cvar_overrides) {
    const auto& cvars = xello::base::CVarRegistry::Instance();

    GamepadMappingConfig mapping = GamepadMappingConfig::FromCVars();
    mapping.deadzone_mode = impl_->config.gc_config.mapping.deadzone_mode;
    mapping.left_response_exponent = impl_->config.gc_config.mapping.left_response_exponent;
    mapping.right_response_exponent = impl_->config.gc_config.mapping.right_response_exponent;
    mapping.left_outer_deadzone = impl_->config.gc_config.mapping.left_outer_deadzone;
    mapping.right_outer_deadzone = impl_->config.gc_config.mapping.right_outer_deadzone;
    mapping.trigger_response_exponent = impl_->config.gc_config.mapping.trigger_response_exponent;
    mapping.forward_guide_button_to_guest =
        impl_->config.gc_config.mapping.forward_guide_button_to_guest;
    mapping.map_touchpad_to_back = impl_->config.gc_config.mapping.map_touchpad_to_back;
    mapping.elite_paddle_bindings = impl_->config.gc_config.mapping.elite_paddle_bindings;
    impl_->gc_driver.SetMappingConfig(mapping);
    impl_->keyboard_driver.SetMappingConfig(mapping);

    RumbleMappingConfig rumble = RumbleMappingConfig::FromCVars();
    rumble.master_gain = impl_->config.gc_config.rumble.master_gain;
    rumble.left_sharpness = impl_->config.gc_config.rumble.left_sharpness;
    rumble.right_sharpness = impl_->config.gc_config.rumble.right_sharpness;
    rumble.impulse_trigger_scale = impl_->config.gc_config.rumble.impulse_trigger_scale;
    impl_->gc_driver.SetRumbleConfig(rumble);
    impl_->gc_driver.SetRumbleEnabled(rumble.enabled && impl_->config.gc_config.enable_haptics);

    if (const auto kb_enabled = cvars.Get<bool>("hid.keyboard_enabled"); kb_enabled.has_value()) {
      const bool effective = *kb_enabled && impl_->config.keyboard_enabled;
      impl_->keyboard_fallback_enabled.store(effective, std::memory_order_release);
      impl_->keyboard_driver.SetEnabled(effective);
    }
  }

  std::weak_ptr<Impl> weak_impl = impl_;
  impl_->gc_driver.SetGuideButtonCallback([weak_impl](std::uint32_t user_index, bool pressed) {
    if (auto self = weak_impl.lock();
        self != nullptr && self->initialized.load(std::memory_order_acquire)) {
      self->DispatchGuideButton(user_index, pressed);
    }
  });
  impl_->gc_driver.SetKeystrokeCallback([weak_impl](const XInputKeystroke& ks) {
    if (auto self = weak_impl.lock();
        self != nullptr && self->initialized.load(std::memory_order_acquire) &&
        ks.user_index < max_input_users &&
        !self->virtual_override_active[ks.user_index].load(std::memory_order_acquire)) {
      self->EnqueueKeystroke(ks);
    }
  });
  impl_->gc_driver.SetConnectionCallback(
      [weak_impl](std::uint32_t user_index, bool connected, const ConnectedControllerInfo& info) {
        if (auto self = weak_impl.lock();
            self != nullptr && self->initialized.load(std::memory_order_acquire)) {
          self->HandleConnectionEvent(user_index, connected, info);
        }
      });
  impl_->keyboard_driver.SetGuideButtonCallback(
      [weak_impl](std::uint32_t user_index, bool pressed) {
        if (auto self = weak_impl.lock(); self != nullptr &&
                                          self->initialized.load(std::memory_order_acquire) &&
                                          self->IsSlotServedByKeyboard(0U)) {
          self->DispatchGuideButton(user_index, pressed);
        }
      });
  impl_->keyboard_driver.SetKeystrokeCallback([weak_impl](const XInputKeystroke& ks) {
    if (auto self = weak_impl.lock(); self != nullptr &&
                                      self->initialized.load(std::memory_order_acquire) &&
                                      self->IsSlotServedByKeyboard(0U)) {
      self->EnqueueKeystroke(ks);
    }
  });

  if (!impl_->gc_driver.Initialize()) {
    impl_->keyboard_driver.SetGuideButtonCallback(nullptr);
    impl_->keyboard_driver.SetKeystrokeCallback(nullptr);
    impl_->gc_driver.SetGuideButtonCallback(nullptr);
    impl_->gc_driver.SetKeystrokeCallback(nullptr);
    impl_->gc_driver.SetConnectionCallback(nullptr);
    impl_->initialized.store(false, std::memory_order_release);
    return false;
  }
  if (!impl_->keyboard_driver.Initialize()) {
    impl_->keyboard_driver.SetGuideButtonCallback(nullptr);
    impl_->keyboard_driver.SetKeystrokeCallback(nullptr);
    impl_->gc_driver.SetGuideButtonCallback(nullptr);
    impl_->gc_driver.SetKeystrokeCallback(nullptr);
    impl_->gc_driver.SetConnectionCallback(nullptr);
    impl_->gc_driver.Shutdown();
    impl_->initialized.store(false, std::memory_order_release);
    return false;
  }

  XELLO_LOG_INFO(base::LogCategory::kHid,
                 "MacInputSystem initialized (physical_controllers={}, keyboard_fallback={})",
                 impl_->gc_driver.ConnectedCount(), IsKeyboardFallbackEnabled());
  return true;
}

void MacInputSystem::Shutdown() {
  if (!impl_->initialized.exchange(false, std::memory_order_acq_rel)) {
    return;
  }

  impl_->keyboard_driver.SetGuideButtonCallback(nullptr);
  impl_->keyboard_driver.SetKeystrokeCallback(nullptr);
  impl_->gc_driver.SetGuideButtonCallback(nullptr);
  impl_->gc_driver.SetKeystrokeCallback(nullptr);
  impl_->gc_driver.SetConnectionCallback(nullptr);

  impl_->keyboard_driver.Shutdown();
  impl_->gc_driver.Shutdown();

  for (std::uint32_t i = 0U; i < max_input_users; ++i) {
    impl_->virtual_override_active[i].store(false, std::memory_order_release);
    impl_->virtual_slots[i].Reset();
  }

  {
    std::scoped_lock lock(impl_->state_mutex);
    for (auto& synth : impl_->virtual_keystroke_synth) {
      synth.Reset();
    }
    impl_->virtual_last_vibration.fill(XInputVibration{});
    impl_->fallback_last_vibration.fill(XInputVibration{});
    impl_->keystroke_queue.clear();
  }
}

InputResult MacInputSystem::GetState(std::uint32_t user_index, XInputState* out_state) {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  const std::uint64_t poll_start_ns = xello::base::QueryHostUptimeNs();
  std::uint64_t sample_ts_ns = 0U;
  InputResult result = InputResult::kDeviceNotConnected;

  if (impl_->virtual_override_active[user_index].load(std::memory_order_acquire)) {
    const GamepadSlotSnapshot snap = impl_->virtual_slots[user_index].ReadSnapshot();
    if (snap.connected) {
      *out_state = snap.state;
      sample_ts_ns = snap.timestamp_ns;
      result = InputResult::kSuccess;
    }
  } else if (impl_->gc_driver.IsControllerConnected(user_index)) {
    result = impl_->gc_driver.GetState(user_index, out_state, &sample_ts_ns);
  } else if (user_index == 0U && impl_->keyboard_fallback_enabled.load(std::memory_order_acquire)) {
    result = impl_->keyboard_driver.GetState(out_state, &sample_ts_ns);
  }

  const std::uint64_t poll_end_ns = xello::base::QueryHostUptimeNs();
  const std::uint64_t duration_ns =
      (poll_end_ns >= poll_start_ns) ? (poll_end_ns - poll_start_ns) : 0U;

  impl_->total_polls.fetch_add(1U, std::memory_order_relaxed);
  impl_->total_poll_duration_ns.fetch_add(duration_ns, std::memory_order_relaxed);
  impl_->last_poll_duration_ns.store(duration_ns, std::memory_order_relaxed);
  UpdateAtomicMax(impl_->max_poll_duration_ns, duration_ns);

  if (result == InputResult::kSuccess && sample_ts_ns != 0U && poll_end_ns >= sample_ts_ns) {
    impl_->last_event_to_poll_latency_ns.store(poll_end_ns - sample_ts_ns,
                                               std::memory_order_relaxed);
  }

  return result;
}

InputResult MacInputSystem::GetRawState(std::uint32_t user_index, XInputState* out_state) {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  if (impl_->virtual_override_active[user_index].load(std::memory_order_acquire)) {
    const GamepadSlotSnapshot snap = impl_->virtual_slots[user_index].ReadSnapshot();
    if (snap.connected) {
      *out_state = snap.state;
      return InputResult::kSuccess;
    }
    return InputResult::kDeviceNotConnected;
  }
  if (impl_->gc_driver.IsControllerConnected(user_index)) {
    return impl_->gc_driver.GetRawState(user_index, out_state);
  }
  if (user_index == 0U && impl_->keyboard_fallback_enabled.load(std::memory_order_acquire)) {
    return impl_->keyboard_driver.GetState(out_state);
  }
  return InputResult::kDeviceNotConnected;
}

InputResult MacInputSystem::SetState(std::uint32_t user_index, const XInputVibration& vibration) {
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  if (impl_->virtual_override_active[user_index].load(std::memory_order_acquire)) {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->virtual_last_vibration[user_index] = vibration;
    return InputResult::kSuccess;
  }

  if (impl_->gc_driver.IsControllerConnected(user_index)) {
    return impl_->gc_driver.SetVibration(user_index, vibration);
  }

  if (impl_->IsSlotServedByKeyboard(user_index)) {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->fallback_last_vibration[user_index] = vibration;
    return InputResult::kSuccess;
  }

  return InputResult::kDeviceNotConnected;
}

InputResult MacInputSystem::GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                                            XInputCapabilities* out_caps) {
  if (out_caps == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (flags != 0U && (flags & xinput_flag_gamepad) == 0U) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  const bool is_virtual =
      impl_->virtual_override_active[user_index].load(std::memory_order_acquire);
  if (!is_virtual && impl_->gc_driver.IsControllerConnected(user_index)) {
    return impl_->gc_driver.GetCapabilities(user_index, flags, out_caps);
  }

  const bool is_keyboard = !is_virtual && impl_->IsSlotServedByKeyboard(user_index);
  if (!is_virtual && !is_keyboard) {
    return InputResult::kDeviceNotConnected;
  }

  XInputCapabilities caps{};
  caps.type = xinput_devtype_gamepad;
  caps.sub_type = xinput_devsubtype_gamepad;
  caps.flags = is_virtual ? xinput_caps_ffb_supported : 0U;
  caps.gamepad.buttons = xinput_button_standard_mask;
  caps.gamepad.left_trigger = 0xFFU;
  caps.gamepad.right_trigger = 0xFFU;
  caps.gamepad.thumb_lx = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_ly = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_rx = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_ry = static_cast<std::int16_t>(0xFFC0);
  caps.vibration.left_motor_speed = is_virtual ? 0xFF00U : 0U;
  caps.vibration.right_motor_speed = is_virtual ? 0xFF00U : 0U;
  *out_caps = caps;
  return InputResult::kSuccess;
}

InputResult MacInputSystem::GetKeystroke(std::uint32_t user_index, std::uint32_t flags,
                                         XInputKeystroke* out_keystroke) {
  if (out_keystroke == nullptr) {
    return InputResult::kInvalidParameter;
  }
  const bool accept_gamepad = (flags == 0U) || ((flags & xinput_flag_gamepad) != 0U);
  const bool accept_keyboard = (flags == 0U) || ((flags & xinput_flag_keyboard) != 0U);
  if (!accept_gamepad && !accept_keyboard) {
    return InputResult::kInvalidParameter;
  }

  if (user_index != user_index_any) {
    if (user_index >= max_input_users || !IsUserConnected(user_index)) {
      return InputResult::kDeviceNotConnected;
    }
  } else if (ConnectedUserCount() == 0U) {
    return InputResult::kDeviceNotConnected;
  }

  const auto is_gamepad_vk = [](std::uint16_t vk) noexcept {
    return vk >= 0x5800U && vk <= 0x58FFU;
  };

  {
    std::scoped_lock lock(impl_->state_mutex);
    for (auto it = impl_->keystroke_queue.begin(); it != impl_->keystroke_queue.end(); ++it) {
      const bool user_matches =
          (user_index == user_index_any)
              ? (it->user_index < max_input_users && IsUserConnected(it->user_index))
              : (it->user_index == user_index);
      const bool type_matches = is_gamepad_vk(it->virtual_key) ? accept_gamepad : accept_keyboard;
      if (user_matches && type_matches) {
        *out_keystroke = *it;
        impl_->keystroke_queue.erase(it);
        return InputResult::kSuccess;
      }
    }
  }

  if (!accept_gamepad) {
    return InputResult::kEmpty;
  }

  // No edge keystroke queued: synthesize due auto-repeat events (KEYDOWN | REPEAT) for held
  // buttons, D-pad directions, or thumbstick menu navigation directions.
  const std::uint64_t now_ns = xello::base::QueryHostUptimeNs();
  const std::uint32_t first_slot = (user_index == user_index_any) ? 0U : user_index;
  const std::uint32_t last_slot =
      (user_index == user_index_any) ? (max_input_users - 1U) : user_index;

  for (std::uint32_t slot = first_slot; slot <= last_slot; ++slot) {
    if (impl_->virtual_override_active[slot].load(std::memory_order_acquire)) {
      std::scoped_lock lock(impl_->state_mutex);
      if (impl_->virtual_keystroke_synth[slot].PollRepeat(static_cast<std::uint8_t>(slot), now_ns,
                                                          out_keystroke)) {
        return InputResult::kSuccess;
      }
    } else if (impl_->gc_driver.IsControllerConnected(slot)) {
      if (impl_->gc_driver.PollRepeatKeystroke(slot, now_ns, out_keystroke)) {
        return InputResult::kSuccess;
      }
    } else if (impl_->IsSlotServedByKeyboard(slot)) {
      if (impl_->keyboard_driver.PollRepeatKeystroke(now_ns, out_keystroke)) {
        return InputResult::kSuccess;
      }
    }
  }
  return InputResult::kEmpty;
}

void MacInputSystem::SetVirtualState(std::uint32_t user_index, const XInputGamepad& gamepad) {
  if (user_index >= max_input_users) {
    return;
  }
  const std::uint64_t now_ns = xello::base::QueryHostUptimeNs();
  const bool guide = (gamepad.buttons & xinput_button_guide) != 0U;
  (void)impl_->virtual_slots[user_index].Publish(gamepad, true, guide, ControllerKind::kXbox,
                                                 now_ns);
  impl_->virtual_override_active[user_index].store(true, std::memory_order_release);

  std::array<XInputKeystroke, 24U> events{};
  std::size_t count = 0U;
  {
    std::scoped_lock lock(impl_->state_mutex);
    count = impl_->virtual_keystroke_synth[user_index].ProcessGamepadState(
        static_cast<std::uint8_t>(user_index), gamepad, xinput_trigger_threshold, now_ns,
        events.data(), events.size(), /*include_triggers_and_sticks=*/true);
    for (std::size_t i = 0U; i < count; ++i) {
      impl_->EnqueueKeystrokeLocked(events[i]);
    }
  }
}

void MacInputSystem::ClearVirtualState(std::uint32_t user_index) {
  if (user_index >= max_input_users) {
    return;
  }
  impl_->virtual_override_active[user_index].store(false, std::memory_order_release);
  impl_->virtual_slots[user_index].Reset();
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->virtual_keystroke_synth[user_index].Reset();
    impl_->PurgeQueuedKeystrokesForUserLocked(user_index);
    impl_->virtual_last_vibration[user_index] = XInputVibration{};
  }
}

std::string_view MacInputSystem::BackendName() const noexcept { return "gamecontroller"; }

bool MacInputSystem::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

bool MacInputSystem::IsUserConnected(std::uint32_t user_index) const noexcept {
  if (user_index >= max_input_users) {
    return false;
  }
  if (impl_->virtual_override_active[user_index].load(std::memory_order_acquire)) {
    return true;
  }
  if (impl_->gc_driver.IsControllerConnected(user_index)) {
    return true;
  }
  return impl_->IsSlotServedByKeyboard(user_index);
}

std::uint32_t MacInputSystem::ConnectedUserCount() const noexcept {
  std::uint32_t count = 0U;
  for (std::uint32_t i = 0U; i < max_input_users; ++i) {
    if (IsUserConnected(i)) {
      ++count;
    }
  }
  return count;
}

ConnectedControllerInfo MacInputSystem::GetControllerInfo(std::uint32_t user_index) const {
  if (user_index >= max_input_users) {
    ConnectedControllerInfo empty{};
    empty.user_index = user_index;
    return empty;
  }

  if (impl_->virtual_override_active[user_index].load(std::memory_order_acquire)) {
    ConnectedControllerInfo info{};
    info.user_index = user_index;
    info.connected = true;
    info.kind = ControllerKind::kXbox;
    info.vendor_name = "Virtual Controller";
    info.product_category = "Virtual";
    return info;
  }

  if (impl_->gc_driver.IsControllerConnected(user_index)) {
    return impl_->gc_driver.GetControllerInfo(user_index);
  }

  if (impl_->IsSlotServedByKeyboard(user_index)) {
    ConnectedControllerInfo info{};
    info.user_index = 0U;
    info.connected = true;
    info.kind = ControllerKind::kKeyboard;
    info.vendor_name = "Keyboard";
    info.product_category = "Keyboard";
    info.has_home_button = true;
    return info;
  }

  ConnectedControllerInfo empty{};
  empty.user_index = user_index;
  return empty;
}

std::array<ConnectedControllerInfo, max_input_users> MacInputSystem::GetAllControllerInfo() const {
  std::array<ConnectedControllerInfo, max_input_users> all{};
  for (std::uint32_t i = 0U; i < max_input_users; ++i) {
    all[i] = GetControllerInfo(i);
  }
  return all;
}

void MacInputSystem::SetKeyboardFallbackEnabled(bool enabled) noexcept {
  impl_->keyboard_fallback_enabled.store(enabled, std::memory_order_release);
  impl_->keyboard_driver.SetEnabled(enabled);
}

bool MacInputSystem::IsKeyboardFallbackEnabled() const noexcept {
  return impl_->keyboard_fallback_enabled.load(std::memory_order_acquire) &&
         impl_->keyboard_driver.IsEnabled();
}

bool MacInputSystem::SetKeyState(std::uint16_t mac_key_code, bool pressed) {
  return impl_->keyboard_driver.SetKeyState(mac_key_code, pressed);
}

bool MacInputSystem::HandleAppKitKeyEvent(const void* ns_event) {
  return impl_->keyboard_driver.HandleAppKitKeyEvent(ns_event);
}

bool MacInputSystem::HandleGCKeyCode(std::int64_t gc_key_code, bool pressed) {
  return impl_->keyboard_driver.HandleGCKeyCode(gc_key_code, pressed);
}

void MacInputSystem::ResetKeyboardState() { impl_->keyboard_driver.ResetAllKeys(); }

void MacInputSystem::SetRumbleEnabled(bool enabled) noexcept {
  impl_->gc_driver.SetRumbleEnabled(enabled);
}

bool MacInputSystem::IsRumbleEnabled() const noexcept { return impl_->gc_driver.IsRumbleEnabled(); }

XInputVibration MacInputSystem::GetLastVibration(std::uint32_t user_index) const noexcept {
  if (user_index >= max_input_users) {
    return XInputVibration{};
  }
  if (impl_->virtual_override_active[user_index].load(std::memory_order_acquire)) {
    std::scoped_lock lock(impl_->state_mutex);
    return impl_->virtual_last_vibration[user_index];
  }
  if (impl_->gc_driver.IsControllerConnected(user_index)) {
    return impl_->gc_driver.GetLastVibration(user_index);
  }
  if (impl_->IsSlotServedByKeyboard(user_index)) {
    std::scoped_lock lock(impl_->state_mutex);
    return impl_->fallback_last_vibration[user_index];
  }
  return XInputVibration{};
}

InputResult MacInputSystem::SetImpulseTriggerVibration(std::uint32_t user_index,
                                                       float left_intensity,
                                                       float right_intensity) {
  return impl_->gc_driver.SetImpulseTriggerVibration(user_index, left_intensity, right_intensity);
}

InputResult MacInputSystem::SetDualSenseAdaptiveTrigger(std::uint32_t user_index,
                                                        bool right_trigger,
                                                        const AdaptiveTriggerConfig& config) {
  return impl_->gc_driver.SetDualSenseAdaptiveTrigger(user_index, right_trigger, config);
}

GuideButtonAction MacInputSystem::QueryGuideButtonSetting() const {
  return impl_->gc_driver.QueryGuideButtonSetting();
}

GuideButtonSettingsResult MacInputSystem::QueryGuideButtonSettingDetailed() const {
  return impl_->gc_driver.QueryGuideButtonSettingDetailed();
}

bool MacInputSystem::OpenGuideButtonSettings(std::string* out_error) const {
  return impl_->gc_driver.OpenGuideButtonSettings(out_error);
}

void MacInputSystem::SetGuideButtonCallback(GuideButtonCallback callback) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->guide_callback = std::move(callback);
}

void MacInputSystem::SetGuideSettingsChangedCallback(GuideSettingsChangedCallback callback) {
  impl_->gc_driver.SetGuideSettingsChangedCallback(std::move(callback));
}

void MacInputSystem::SetConnectionCallback(ControllerConnectionCallback callback) {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->connection_callback = std::move(callback);
}

void MacInputSystem::PushKeystroke(const XInputKeystroke& keystroke) {
  impl_->EnqueueKeystroke(keystroke);
}

void MacInputSystem::SetKeystrokeRepeatConfig(const KeystrokeRepeatConfig& config) noexcept {
  impl_->gc_driver.SetKeystrokeRepeatConfig(config);
  impl_->keyboard_driver.SetKeystrokeRepeatConfig(config);
  std::scoped_lock lock(impl_->state_mutex);
  impl_->repeat_config = config;
  for (auto& synth : impl_->virtual_keystroke_synth) {
    synth.SetRepeatConfig(config);
  }
}

KeystrokeRepeatConfig MacInputSystem::GetKeystrokeRepeatConfig() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->repeat_config;
}

InputLatencyStats MacInputSystem::GetLatencyStats() const noexcept {
  InputLatencyStats stats{};
  stats.total_polls = impl_->total_polls.load(std::memory_order_relaxed);
  stats.total_poll_duration_ns = impl_->total_poll_duration_ns.load(std::memory_order_relaxed);
  stats.last_poll_duration_ns = impl_->last_poll_duration_ns.load(std::memory_order_relaxed);
  stats.max_poll_duration_ns = impl_->max_poll_duration_ns.load(std::memory_order_relaxed);
  stats.last_event_to_poll_latency_ns =
      impl_->last_event_to_poll_latency_ns.load(std::memory_order_relaxed);
  return stats;
}

void MacInputSystem::ResetLatencyStats() noexcept {
  impl_->total_polls.store(0U, std::memory_order_relaxed);
  impl_->total_poll_duration_ns.store(0U, std::memory_order_relaxed);
  impl_->last_poll_duration_ns.store(0U, std::memory_order_relaxed);
  impl_->max_poll_duration_ns.store(0U, std::memory_order_relaxed);
  impl_->last_event_to_poll_latency_ns.store(0U, std::memory_order_relaxed);
}

GCInputDriver& MacInputSystem::gc_driver() noexcept { return impl_->gc_driver; }

const GCInputDriver& MacInputSystem::gc_driver() const noexcept { return impl_->gc_driver; }

KeyboardDriver& MacInputSystem::keyboard_driver() noexcept { return impl_->keyboard_driver; }

const KeyboardDriver& MacInputSystem::keyboard_driver() const noexcept {
  return impl_->keyboard_driver;
}

}  // namespace xello::hid
