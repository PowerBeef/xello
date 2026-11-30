// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/hid/keyboard_driver.h"

#include "xmetal/base/clock.h"
#include "xmetal/base/logging.h"

#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace xmetal::hid {

namespace {

constexpr std::uint16_t max_tracked_mac_keycode = 255U;
constexpr float inv_sqrt2 = 0.7071067811865475f;

[[nodiscard]] std::uint16_t TranslateGCKeyCodeToMacVK(GCKeyCode code) noexcept {
  struct GCKeyMapping {
    GCKeyCode gc_code;
    std::uint16_t mac_vk;
  };
  static const std::array<GCKeyMapping, 31U> table{{
      {GCKeyCodeKeyW, mac_vk_w},
      {GCKeyCodeKeyA, mac_vk_a},
      {GCKeyCodeKeyS, mac_vk_s},
      {GCKeyCodeKeyD, mac_vk_d},
      {GCKeyCodeKeyF, mac_vk_f},
      {GCKeyCodeKeyZ, mac_vk_z},
      {GCKeyCodeKeyX, mac_vk_x},
      {GCKeyCodeKeyC, mac_vk_c},
      {GCKeyCodeKeyV, mac_vk_v},
      {GCKeyCodeKeyQ, mac_vk_q},
      {GCKeyCodeKeyE, mac_vk_e},
      {GCKeyCodeKeyR, mac_vk_r},
      {GCKeyCodeKeyI, mac_vk_i},
      {GCKeyCodeKeyJ, mac_vk_j},
      {GCKeyCodeKeyK, mac_vk_k},
      {GCKeyCodeKeyL, mac_vk_l},
      {GCKeyCodeOne, mac_vk_1},
      {GCKeyCodeTwo, mac_vk_2},
      {GCKeyCodeThree, mac_vk_3},
      {GCKeyCodeFour, mac_vk_4},
      {GCKeyCodeSpacebar, mac_vk_space},
      {GCKeyCodeReturnOrEnter, mac_vk_return},
      {GCKeyCodeTab, mac_vk_tab},
      {GCKeyCodeDeleteOrBackspace, mac_vk_delete},
      {GCKeyCodeEscape, mac_vk_escape},
      {GCKeyCodeLeftShift, mac_vk_left_shift},
      {GCKeyCodeLeftControl, mac_vk_left_control},
      {GCKeyCodeUpArrow, mac_vk_up_arrow},
      {GCKeyCodeDownArrow, mac_vk_down_arrow},
      {GCKeyCodeLeftArrow, mac_vk_left_arrow},
      {GCKeyCodeRightArrow, mac_vk_right_arrow},
  }};
  for (const auto& entry : table) {
    if (entry.gc_code == code) {
      return entry.mac_vk;
    }
  }
  return mac_vk_unbound;
}

void EmitButtonKeystrokeDiff(std::uint16_t prev_buttons, std::uint16_t new_buttons,
                             const KeystrokeEmitCallback& cb) {
  if (!cb || prev_buttons == new_buttons) {
    return;
  }
  const std::uint16_t changed = static_cast<std::uint16_t>(prev_buttons ^ new_buttons);
  for (std::uint32_t bit = 0U; bit < 16U; ++bit) {
    const auto mask = static_cast<std::uint16_t>(1U << bit);
    if ((changed & mask) == 0U) {
      continue;
    }
    const std::uint16_t vk = XInputButtonBitToVirtualKey(mask);
    if (vk == 0U) {
      continue;
    }
    XInputKeystroke ks{};
    ks.virtual_key = vk;
    ks.flags = ((new_buttons & mask) != 0U) ? xinput_keystroke_keydown : xinput_keystroke_keyup;
    ks.user_index = 0U;
    cb(ks);
  }
}

}  // namespace

struct KeyboardDriver::Impl {
  struct SharedState {
    std::atomic<bool> alive{true};
    std::atomic<bool> initialized{false};
    std::atomic<bool> enabled{true};
    std::atomic<bool> last_guide_pressed{false};
    std::atomic<std::uint16_t> last_buttons{0U};

    // Lock-free 256-bit pressed-key bitset covering macOS virtual keycodes 0..255.
    std::array<std::atomic<std::uint64_t>, 4U> key_bits{};
    AtomicGamepadSlot atomic_slot{};

    mutable std::mutex mutex;
    KeyboardDriverConfig config{};
    GuideButtonCallback guide_callback;
    KeystrokeEmitCallback keystroke_callback;

    [[nodiscard]] bool TestKeyBit(std::uint16_t key_code) const noexcept {
      if (key_code > max_tracked_mac_keycode) {
        return false;
      }
      const std::size_t word_idx = key_code >> 6U;
      const std::uint64_t bit_mask = 1ULL << (key_code & 63U);
      return (key_bits[word_idx].load(std::memory_order_acquire) & bit_mask) != 0U;
    }

    [[nodiscard]] bool IsBoundKeyPressed(std::uint16_t primary,
                                         std::uint16_t alternate = mac_vk_unbound) const noexcept {
      return TestKeyBit(primary) || (alternate != mac_vk_unbound && TestKeyBit(alternate));
    }

    [[nodiscard]] RawGamepadSample BuildSampleLocked(const KeyboardBindings& b) const noexcept {
      RawGamepadSample sample{};
      sample.kind = ControllerKind::kKeyboard;

      float lx = 0.0f;
      float ly = 0.0f;
      if (TestKeyBit(b.left_stick_right)) {
        lx += 1.0f;
      }
      if (TestKeyBit(b.left_stick_left)) {
        lx -= 1.0f;
      }
      if (TestKeyBit(b.left_stick_up)) {
        ly += 1.0f;
      }
      if (TestKeyBit(b.left_stick_down)) {
        ly -= 1.0f;
      }
      if (lx != 0.0f && ly != 0.0f) {
        lx *= inv_sqrt2;
        ly *= inv_sqrt2;
      }
      sample.left_stick_x = lx;
      sample.left_stick_y = ly;

      float rx = 0.0f;
      float ry = 0.0f;
      if (TestKeyBit(b.right_stick_right)) {
        rx += 1.0f;
      }
      if (TestKeyBit(b.right_stick_left)) {
        rx -= 1.0f;
      }
      if (TestKeyBit(b.right_stick_up)) {
        ry += 1.0f;
      }
      if (TestKeyBit(b.right_stick_down)) {
        ry -= 1.0f;
      }
      if (rx != 0.0f && ry != 0.0f) {
        rx *= inv_sqrt2;
        ry *= inv_sqrt2;
      }
      sample.right_stick_x = rx;
      sample.right_stick_y = ry;

      std::uint16_t buttons = 0U;
      if (TestKeyBit(b.dpad_up)) {
        buttons |= xinput_button_dpad_up;
      }
      if (TestKeyBit(b.dpad_down)) {
        buttons |= xinput_button_dpad_down;
      }
      if (TestKeyBit(b.dpad_left)) {
        buttons |= xinput_button_dpad_left;
      }
      if (TestKeyBit(b.dpad_right)) {
        buttons |= xinput_button_dpad_right;
      }
      if (IsBoundKeyPressed(b.button_a, b.button_a_alt)) {
        buttons |= xinput_button_a;
      }
      if (TestKeyBit(b.button_b)) {
        buttons |= xinput_button_b;
      }
      if (TestKeyBit(b.button_x)) {
        buttons |= xinput_button_x;
      }
      if (TestKeyBit(b.button_y)) {
        buttons |= xinput_button_y;
      }
      if (TestKeyBit(b.left_shoulder)) {
        buttons |= xinput_button_left_shoulder;
      }
      if (TestKeyBit(b.right_shoulder)) {
        buttons |= xinput_button_right_shoulder;
      }
      if (TestKeyBit(b.left_thumb)) {
        buttons |= xinput_button_left_thumb;
      }
      if (TestKeyBit(b.right_thumb)) {
        buttons |= xinput_button_right_thumb;
      }
      if (TestKeyBit(b.button_start)) {
        buttons |= xinput_button_start;
      }
      if (IsBoundKeyPressed(b.button_back, b.button_back_alt)) {
        buttons |= xinput_button_back;
      }

      sample.guide_pressed = TestKeyBit(b.button_guide);
      if (sample.guide_pressed) {
        buttons |= xinput_button_guide;
      }

      sample.buttons = buttons;
      sample.left_trigger = IsBoundKeyPressed(b.left_trigger, b.left_trigger_alt) ? 1.0f : 0.0f;
      sample.right_trigger = IsBoundKeyPressed(b.right_trigger, b.right_trigger_alt) ? 1.0f : 0.0f;
      return sample;
    }

    void RecomputeAndPublish() {
      KeyboardBindings bindings_copy{};
      GamepadMappingConfig mapping_copy{};
      GuideButtonCallback guide_cb;
      KeystrokeEmitCallback ks_cb;
      {
        std::scoped_lock lock(mutex);
        bindings_copy = config.bindings;
        mapping_copy = config.mapping;
        guide_cb = guide_callback;
        ks_cb = keystroke_callback;
      }

      const bool is_enabled = enabled.load(std::memory_order_acquire);
      const RawGamepadSample raw = BuildSampleLocked(bindings_copy);
      // Keyboard stick inputs are exact digital unit vectors; bypass analog drift deadzone when
      // mapping keyboard axes while preserving configured trigger & guide policies.
      GamepadMappingConfig kb_mapping = mapping_copy;
      kb_mapping.deadzone_mode = DeadzoneMode::kNone;
      const XInputGamepad gamepad =
          is_enabled ? ConvertRawSampleToXInputGamepad(raw, kb_mapping) : XInputGamepad{};
      const std::uint64_t now_ns = xmetal::base::QueryHostUptimeNs();

      (void)atomic_slot.Publish(gamepad, is_enabled, is_enabled && raw.guide_pressed,
                                ControllerKind::kKeyboard, now_ns);

      const std::uint16_t prev_buttons =
          last_buttons.exchange(gamepad.buttons, std::memory_order_acq_rel);
      if (is_enabled && ks_cb) {
        EmitButtonKeystrokeDiff(prev_buttons, gamepad.buttons, ks_cb);
      }

      const bool guide_now = is_enabled && raw.guide_pressed;
      const bool prev_guide = last_guide_pressed.exchange(guide_now, std::memory_order_acq_rel);
      if (prev_guide != guide_now && guide_cb) {
        guide_cb(0U, guide_now);
      }
    }

    bool SetKeyState(std::uint16_t mac_key_code, bool pressed) {
      if (mac_key_code > max_tracked_mac_keycode) {
        return false;
      }
      const std::size_t word_idx = mac_key_code >> 6U;
      const std::uint64_t bit_mask = 1ULL << (mac_key_code & 63U);
      const std::uint64_t prev =
          pressed ? key_bits[word_idx].fetch_or(bit_mask, std::memory_order_acq_rel)
                  : key_bits[word_idx].fetch_and(~bit_mask, std::memory_order_acq_rel);
      if (((prev & bit_mask) != 0U) == pressed) {
        return false;
      }
      RecomputeAndPublish();
      return true;
    }

    bool HandleNSEvent(NSEvent* event) {
      if (event == nil) {
        return false;
      }
      const NSEventType type = event.type;
      if (type == NSEventTypeKeyDown || type == NSEventTypeKeyUp) {
        return SetKeyState(event.keyCode, type == NSEventTypeKeyDown);
      }
      if (type == NSEventTypeFlagsChanged) {
        const NSEventModifierFlags flags = event.modifierFlags;
        const bool shift_changed =
            SetKeyState(mac_vk_left_shift, (flags & NSEventModifierFlagShift) != 0U);
        const bool ctrl_changed =
            SetKeyState(mac_vk_left_control, (flags & NSEventModifierFlagControl) != 0U);
        return shift_changed || ctrl_changed;
      }
      return false;
    }
  };

  std::shared_ptr<SharedState> shared;
  id appkit_monitor = nil;
  id gc_kb_connect_observer = nil;
  id gc_kb_disconnect_observer = nil;
  GCKeyboard* attached_gc_keyboard = nil;

  explicit Impl(KeyboardDriverConfig cfg) : shared(std::make_shared<SharedState>()) {
    shared->config = cfg;
    shared->enabled.store(cfg.enabled, std::memory_order_release);
  }

  void AttachGCKeyboard(GCKeyboard* keyboard) {
    if (keyboard == nil || keyboard.keyboardInput == nil) {
      return;
    }
    attached_gc_keyboard = keyboard;
    std::weak_ptr<SharedState> weak_shared = shared;
    keyboard.keyboardInput.keyChangedHandler = ^(GCKeyboardInput* /*kb*/,
                                                 GCControllerButtonInput* /*key*/,
                                                 GCKeyCode key_code, BOOL pressed) {
      if (auto s = weak_shared.lock(); s != nullptr && s->alive.load(std::memory_order_acquire)) {
        (void)s->SetKeyState(TranslateGCKeyCodeToMacVK(key_code), pressed == YES);
      }
    };
  }
};

KeyboardDriver::KeyboardDriver(KeyboardDriverConfig config)
    : impl_(std::make_unique<Impl>(config)) {}

KeyboardDriver::~KeyboardDriver() { Shutdown(); }

bool KeyboardDriver::Initialize() {
  if (impl_->shared->initialized.exchange(true, std::memory_order_acq_rel)) {
    return true;
  }

  EnsureHidCVarsRegistered();
  impl_->shared->alive.store(true, std::memory_order_release);

  KeyboardDriverConfig cfg_copy{};
  {
    std::scoped_lock lock(impl_->shared->mutex);
    cfg_copy = impl_->shared->config;
  }

  impl_->shared->RecomputeAndPublish();

  @autoreleasepool {
    if (cfg_copy.install_appkit_monitor) {
      std::weak_ptr<Impl::SharedState> weak_shared = impl_->shared;
      const NSEventMask mask = NSEventMaskKeyDown | NSEventMaskKeyUp | NSEventMaskFlagsChanged;
      impl_->appkit_monitor =
          [NSEvent addLocalMonitorForEventsMatchingMask:mask
                                                handler:^NSEvent* _Nullable(NSEvent* event) {
                                                  if (auto s = weak_shared.lock();
                                                      s != nullptr &&
                                                      s->alive.load(std::memory_order_acquire) &&
                                                      s->enabled.load(std::memory_order_acquire)) {
                                                    (void)s->HandleNSEvent(event);
                                                  }
                                                  return event;
                                                }];
    }

    if (cfg_copy.enable_gc_keyboard) {
      Impl* raw_impl = impl_.get();
      std::weak_ptr<Impl::SharedState> weak_shared = impl_->shared;
      impl_->gc_kb_connect_observer = [NSNotificationCenter.defaultCenter
          addObserverForName:GCKeyboardDidConnectNotification
                      object:nil
                       queue:nil
                  usingBlock:^(NSNotification* note) {
                    if (auto s = weak_shared.lock();
                        s != nullptr && s->alive.load(std::memory_order_acquire) &&
                        [note.object isKindOfClass:[GCKeyboard class]]) {
                      raw_impl->AttachGCKeyboard(static_cast<GCKeyboard*>(note.object));
                    }
                  }];

      impl_->gc_kb_disconnect_observer = [NSNotificationCenter.defaultCenter
          addObserverForName:GCKeyboardDidDisconnectNotification
                      object:nil
                       queue:nil
                  usingBlock:^(NSNotification* /*note*/) {
                    if (auto s = weak_shared.lock(); s != nullptr &&
                                                     s->alive.load(std::memory_order_acquire) &&
                                                     raw_impl->attached_gc_keyboard != nil) {
                      raw_impl->attached_gc_keyboard.keyboardInput.keyChangedHandler = nil;
                      raw_impl->attached_gc_keyboard = nil;
                    }
                  }];

      if (GCKeyboard* coalesced = [GCKeyboard coalescedKeyboard]; coalesced != nil) {
        impl_->AttachGCKeyboard(coalesced);
      }
    }
  }

  XMETAL_LOG_INFO(base::LogCategory::kHid, "KeyboardDriver initialized (enabled={})", IsEnabled());
  return true;
}

void KeyboardDriver::Shutdown() {
  if (!impl_->shared->initialized.exchange(false, std::memory_order_acq_rel)) {
    return;
  }

  impl_->shared->alive.store(false, std::memory_order_release);

  @autoreleasepool {
    if (impl_->appkit_monitor != nil) {
      [NSEvent removeMonitor:impl_->appkit_monitor];
      impl_->appkit_monitor = nil;
    }
    if (impl_->gc_kb_connect_observer != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:impl_->gc_kb_connect_observer];
      impl_->gc_kb_connect_observer = nil;
    }
    if (impl_->gc_kb_disconnect_observer != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:impl_->gc_kb_disconnect_observer];
      impl_->gc_kb_disconnect_observer = nil;
    }
    if (impl_->attached_gc_keyboard != nil) {
      impl_->attached_gc_keyboard.keyboardInput.keyChangedHandler = nil;
      impl_->attached_gc_keyboard = nil;
    }
  }

  for (auto& word : impl_->shared->key_bits) {
    word.store(0U, std::memory_order_release);
  }
  impl_->shared->last_guide_pressed.store(false, std::memory_order_release);
  impl_->shared->last_buttons.store(0U, std::memory_order_release);
  impl_->shared->atomic_slot.Reset();
}

bool KeyboardDriver::IsInitialized() const noexcept {
  return impl_->shared->initialized.load(std::memory_order_acquire);
}

bool KeyboardDriver::SetKeyState(std::uint16_t mac_key_code, bool pressed) {
  return impl_->shared->SetKeyState(mac_key_code, pressed);
}

bool KeyboardDriver::HandleAppKitKeyEvent(const void* ns_event) {
  if (ns_event == nullptr) {
    return false;
  }
  @autoreleasepool {
    NSEvent* event = (__bridge NSEvent*)ns_event;
    return impl_->shared->HandleNSEvent(event);
  }
}

bool KeyboardDriver::HandleGCKeyCode(std::int64_t gc_key_code, bool pressed) {
  const std::uint16_t mac_vk = TranslateGCKeyCodeToMacVK(static_cast<GCKeyCode>(gc_key_code));
  if (mac_vk == mac_vk_unbound) {
    return false;
  }
  return SetKeyState(mac_vk, pressed);
}

void KeyboardDriver::ResetAllKeys() {
  for (auto& word : impl_->shared->key_bits) {
    word.store(0U, std::memory_order_release);
  }
  impl_->shared->RecomputeAndPublish();
}

bool KeyboardDriver::IsKeyPressed(std::uint16_t mac_key_code) const noexcept {
  return impl_->shared->TestKeyBit(mac_key_code);
}

bool KeyboardDriver::IsGuidePressed() const noexcept {
  return impl_->shared->last_guide_pressed.load(std::memory_order_acquire);
}

InputResult KeyboardDriver::GetState(XInputState* out_state,
                                     std::uint64_t* out_sample_timestamp_ns) const noexcept {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (!impl_->shared->enabled.load(std::memory_order_acquire)) {
    return InputResult::kDeviceNotConnected;
  }
  const GamepadSlotSnapshot snap = impl_->shared->atomic_slot.ReadSnapshot();
  if (!snap.connected) {
    return InputResult::kDeviceNotConnected;
  }
  *out_state = snap.state;
  if (out_sample_timestamp_ns != nullptr) {
    *out_sample_timestamp_ns = snap.timestamp_ns;
  }
  return InputResult::kSuccess;
}

void KeyboardDriver::SetEnabled(bool enabled) noexcept {
  impl_->shared->enabled.store(enabled, std::memory_order_release);
  impl_->shared->RecomputeAndPublish();
}

bool KeyboardDriver::IsEnabled() const noexcept {
  return impl_->shared->enabled.load(std::memory_order_acquire);
}

void KeyboardDriver::SetBindings(const KeyboardBindings& bindings) {
  {
    std::scoped_lock lock(impl_->shared->mutex);
    impl_->shared->config.bindings = bindings;
  }
  impl_->shared->RecomputeAndPublish();
}

KeyboardBindings KeyboardDriver::GetBindings() const {
  std::scoped_lock lock(impl_->shared->mutex);
  return impl_->shared->config.bindings;
}

void KeyboardDriver::SetMappingConfig(const GamepadMappingConfig& config) {
  {
    std::scoped_lock lock(impl_->shared->mutex);
    impl_->shared->config.mapping = config;
  }
  impl_->shared->RecomputeAndPublish();
}

GamepadMappingConfig KeyboardDriver::GetMappingConfig() const {
  std::scoped_lock lock(impl_->shared->mutex);
  return impl_->shared->config.mapping;
}

void KeyboardDriver::SetGuideButtonCallback(GuideButtonCallback callback) {
  std::scoped_lock lock(impl_->shared->mutex);
  impl_->shared->guide_callback = std::move(callback);
}

void KeyboardDriver::SetKeystrokeCallback(KeystrokeEmitCallback callback) {
  std::scoped_lock lock(impl_->shared->mutex);
  impl_->shared->keystroke_callback = std::move(callback);
}

RawGamepadSample KeyboardDriver::SampleCurrentState() const noexcept {
  KeyboardBindings bindings_copy{};
  {
    std::scoped_lock lock(impl_->shared->mutex);
    bindings_copy = impl_->shared->config.bindings;
  }
  return impl_->shared->BuildSampleLocked(bindings_copy);
}

bool KeyboardDriver::DispatchSyntheticAppKitKeyEventForTesting(std::uint16_t mac_key_code,
                                                               bool key_down) {
  @autoreleasepool {
    NSEvent* event = [NSEvent keyEventWithType:(key_down ? NSEventTypeKeyDown : NSEventTypeKeyUp)
                                      location:NSZeroPoint
                                 modifierFlags:0
                                     timestamp:0.0
                                  windowNumber:0
                                       context:nil
                                    characters:@""
                   charactersIgnoringModifiers:@""
                                     isARepeat:NO
                                       keyCode:mac_key_code];
    return HandleAppKitKeyEvent((__bridge const void*)event);
  }
}

bool KeyboardDriver::DispatchSyntheticAppKitFlagsEventForTesting(bool shift_down, bool ctrl_down) {
  @autoreleasepool {
    NSEventModifierFlags flags = 0;
    if (shift_down) {
      flags |= NSEventModifierFlagShift;
    }
    if (ctrl_down) {
      flags |= NSEventModifierFlagControl;
    }
    NSEvent* event = [NSEvent keyEventWithType:NSEventTypeFlagsChanged
                                      location:NSZeroPoint
                                 modifierFlags:flags
                                     timestamp:0.0
                                  windowNumber:0
                                       context:nil
                                    characters:@""
                   charactersIgnoringModifiers:@""
                                     isARepeat:NO
                                       keyCode:mac_vk_left_shift];
    return HandleAppKitKeyEvent((__bridge const void*)event);
  }
}

}  // namespace xmetal::hid
