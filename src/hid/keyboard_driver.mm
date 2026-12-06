// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/hid/keyboard_driver.h"

#include "xello/base/clock.h"
#include "xello/base/logging.h"

#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <utility>

namespace xello::hid {

namespace {

constexpr std::uint16_t max_tracked_mac_keycode = 255U;
constexpr float inv_sqrt2 = 0.7071067811865475f;

[[nodiscard]] std::uint16_t TranslateGCKeyCodeToMacVK(GCKeyCode code) noexcept {
  struct GCKeyMapping {
    GCKeyCode gc_code;
    std::uint16_t mac_vk;
  };
  static const std::array<GCKeyMapping, 31U> table{{
      {.gc_code = GCKeyCodeKeyW, .mac_vk = mac_vk_w},
      {.gc_code = GCKeyCodeKeyA, .mac_vk = mac_vk_a},
      {.gc_code = GCKeyCodeKeyS, .mac_vk = mac_vk_s},
      {.gc_code = GCKeyCodeKeyD, .mac_vk = mac_vk_d},
      {.gc_code = GCKeyCodeKeyF, .mac_vk = mac_vk_f},
      {.gc_code = GCKeyCodeKeyZ, .mac_vk = mac_vk_z},
      {.gc_code = GCKeyCodeKeyX, .mac_vk = mac_vk_x},
      {.gc_code = GCKeyCodeKeyC, .mac_vk = mac_vk_c},
      {.gc_code = GCKeyCodeKeyV, .mac_vk = mac_vk_v},
      {.gc_code = GCKeyCodeKeyQ, .mac_vk = mac_vk_q},
      {.gc_code = GCKeyCodeKeyE, .mac_vk = mac_vk_e},
      {.gc_code = GCKeyCodeKeyR, .mac_vk = mac_vk_r},
      {.gc_code = GCKeyCodeKeyI, .mac_vk = mac_vk_i},
      {.gc_code = GCKeyCodeKeyJ, .mac_vk = mac_vk_j},
      {.gc_code = GCKeyCodeKeyK, .mac_vk = mac_vk_k},
      {.gc_code = GCKeyCodeKeyL, .mac_vk = mac_vk_l},
      {.gc_code = GCKeyCodeOne, .mac_vk = mac_vk_1},
      {.gc_code = GCKeyCodeTwo, .mac_vk = mac_vk_2},
      {.gc_code = GCKeyCodeThree, .mac_vk = mac_vk_3},
      {.gc_code = GCKeyCodeFour, .mac_vk = mac_vk_4},
      {.gc_code = GCKeyCodeSpacebar, .mac_vk = mac_vk_space},
      {.gc_code = GCKeyCodeReturnOrEnter, .mac_vk = mac_vk_return},
      {.gc_code = GCKeyCodeTab, .mac_vk = mac_vk_tab},
      {.gc_code = GCKeyCodeDeleteOrBackspace, .mac_vk = mac_vk_delete},
      {.gc_code = GCKeyCodeEscape, .mac_vk = mac_vk_escape},
      {.gc_code = GCKeyCodeLeftShift, .mac_vk = mac_vk_left_shift},
      {.gc_code = GCKeyCodeLeftControl, .mac_vk = mac_vk_left_control},
      {.gc_code = GCKeyCodeUpArrow, .mac_vk = mac_vk_up_arrow},
      {.gc_code = GCKeyCodeDownArrow, .mac_vk = mac_vk_down_arrow},
      {.gc_code = GCKeyCodeLeftArrow, .mac_vk = mac_vk_left_arrow},
      {.gc_code = GCKeyCodeRightArrow, .mac_vk = mac_vk_right_arrow},
  }};
  for (const auto& entry : table) {
    if (entry.gc_code == code) {
      return entry.mac_vk;
    }
  }
  return mac_vk_unbound;
}

}  // namespace

struct KeyboardDriver::Impl : public std::enable_shared_from_this<KeyboardDriver::Impl> {
  std::atomic<bool> alive{true};
  std::atomic<bool> initialized{false};
  std::atomic<bool> enabled{true};
  std::atomic<bool> last_guide_pressed{false};

  // Lock-free 256-bit pressed-key bitset covering macOS virtual keycodes 0..255.
  std::array<std::atomic<std::uint64_t>, 4U> key_bits{};
  AtomicGamepadSlot atomic_slot{};

  mutable std::mutex mutex;
  KeyboardDriverConfig config{};
  KeystrokeSynthesizer keystroke_synth{};
  GuideButtonCallback guide_callback;
  KeystrokeEmitCallback keystroke_callback;

  // Objective-C ARC objects guarded by `mutex` (snapshot under lock, use outside).
  id appkit_monitor = nil;
  id resign_active_observer = nil;
  id resign_key_observer = nil;
  id gc_kb_connect_observer = nil;
  id gc_kb_disconnect_observer = nil;
  NSOperationQueue* notification_queue = nil;
  GCKeyboard* attached_gc_keyboard = nil;

  explicit Impl(KeyboardDriverConfig cfg) : config(cfg) {
    enabled.store(cfg.enabled, std::memory_order_release);
  }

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
    // Keyboard stick inputs are exact digital unit vectors; bypass analog drift deadzone and
    // analog response curves while preserving configured trigger & guide policies.
    GamepadMappingConfig kb_mapping = mapping_copy;
    kb_mapping.deadzone_mode = DeadzoneMode::kNone;
    kb_mapping.left_response_exponent = default_response_exponent;
    kb_mapping.right_response_exponent = default_response_exponent;
    kb_mapping.left_outer_deadzone = 0;
    kb_mapping.right_outer_deadzone = 0;
    kb_mapping.trigger_response_exponent = default_response_exponent;
    const XInputGamepad gamepad =
        is_enabled ? ConvertRawSampleToXInputGamepad(raw, kb_mapping) : XInputGamepad{};
    const std::uint64_t now_ns = xello::base::QueryHostUptimeNs();

    (void)atomic_slot.Publish(gamepad, is_enabled, is_enabled && raw.guide_pressed,
                              ControllerKind::kKeyboard, now_ns);

    std::array<XInputKeystroke, 24U> emitted{};
    std::size_t emitted_count = 0U;
    {
      std::scoped_lock lock(mutex);
      if (is_enabled) {
        emitted_count = keystroke_synth.ProcessGamepadState(
            0U, gamepad, kb_mapping.trigger_threshold, now_ns, emitted.data(), emitted.size(),
            /*include_triggers_and_sticks=*/true);
      } else {
        keystroke_synth.Reset();
      }
    }
    if (is_enabled && ks_cb) {
      for (std::size_t i = 0U; i < emitted_count; ++i) {
        ks_cb(emitted[i]);
      }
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

  void ResetAllKeys() {
    for (auto& word : key_bits) {
      word.store(0U, std::memory_order_release);
    }
    RecomputeAndPublish();
  }

  bool HandleNSEvent(NSEvent* event) {
    if (event == nil) {
      return false;
    }
    const NSEventType type = event.type;
    if (type == NSEventTypeKeyDown) {
      // Ignore Command-modified shortcuts (e.g. Cmd+F fullscreen, Cmd+Tab, Cmd+H) because macOS
      // swallows the matching KeyUp, which would otherwise stick the mapped trigger/button.
      if ((event.modifierFlags & NSEventModifierFlagCommand) != 0U) {
        return false;
      }
      return SetKeyState(event.keyCode, true);
    }
    if (type == NSEventTypeKeyUp) {
      return SetKeyState(event.keyCode, false);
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

  void AttachGCKeyboard(GCKeyboard* keyboard) {
    if (keyboard == nil || keyboard.keyboardInput == nil) {
      return;
    }
    GCKeyboard* prev_keyboard = nil;
    {
      std::scoped_lock lock(mutex);
      if (!alive.load(std::memory_order_acquire)) {
        return;
      }
      if (attached_gc_keyboard == keyboard) {
        return;
      }
      prev_keyboard = attached_gc_keyboard;
      attached_gc_keyboard = keyboard;
    }
    if (prev_keyboard != nil && prev_keyboard.keyboardInput != nil) {
      prev_keyboard.keyboardInput.keyChangedHandler = nil;
    }

    std::weak_ptr<Impl> weak_impl = weak_from_this();
    keyboard.keyboardInput.keyChangedHandler =
        ^(GCKeyboardInput* /*kb*/, GCControllerButtonInput* /*key*/, GCKeyCode key_code,
          BOOL pressed) {
          if (auto self = weak_impl.lock();
              self != nullptr && self->alive.load(std::memory_order_acquire)) {
            (void)self->SetKeyState(TranslateGCKeyCodeToMacVK(key_code), pressed == YES);
          }
        };
  }

  void DetachGCKeyboard(GCKeyboard* keyboard) {
    GCKeyboard* to_clear = nil;
    {
      std::scoped_lock lock(mutex);
      if (attached_gc_keyboard != nil && (keyboard == nil || attached_gc_keyboard == keyboard)) {
        to_clear = attached_gc_keyboard;
        attached_gc_keyboard = nil;
      }
    }
    if (to_clear != nil && to_clear.keyboardInput != nil) {
      to_clear.keyboardInput.keyChangedHandler = nil;
    }
  }
};

KeyboardDriver::KeyboardDriver(KeyboardDriverConfig config)
    : impl_(std::make_shared<Impl>(config)) {}

KeyboardDriver::~KeyboardDriver() {
  try {
    Shutdown();
  } catch (const std::exception& err) {
    (void)std::fputs("KeyboardDriver::~KeyboardDriver suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("KeyboardDriver::~KeyboardDriver suppressed unknown exception\n", stderr);
  }
}

bool KeyboardDriver::Initialize() {
  if (impl_->initialized.exchange(true, std::memory_order_acq_rel)) {
    return true;
  }

  EnsureHidCVarsRegistered();
  impl_->alive.store(true, std::memory_order_release);

  KeyboardDriverConfig cfg_copy{};
  {
    std::scoped_lock lock(impl_->mutex);
    cfg_copy = impl_->config;
  }

  impl_->RecomputeAndPublish();

  @autoreleasepool {
    std::weak_ptr<Impl> weak_impl = impl_;
    id monitor = nil;
    id resign_active_obs = nil;
    id resign_key_obs = nil;
    NSOperationQueue* notif_queue = nil;
    id conn_obs = nil;
    id disc_obs = nil;

    if (cfg_copy.install_appkit_monitor) {
      const NSEventMask mask = NSEventMaskKeyDown | NSEventMaskKeyUp | NSEventMaskFlagsChanged;
      monitor = [NSEvent
          addLocalMonitorForEventsMatchingMask:mask
                                       handler:^NSEvent* _Nullable(NSEvent* event) {
                                         if (auto self = weak_impl.lock();
                                             self != nullptr &&
                                             self->alive.load(std::memory_order_acquire) &&
                                             self->enabled.load(std::memory_order_acquire)) {
                                           (void)self->HandleNSEvent(event);
                                         }
                                         return event;
                                       }];
    }

    // Clear all held keyboard keys whenever the app resigns active or the window loses key focus
    // (Cmd+Tab, Mission Control, Cmd+F fullscreen transition) so no button/trigger ever sticks.
    resign_active_obs = [NSNotificationCenter.defaultCenter
        addObserverForName:NSApplicationDidResignActiveNotification
                    object:nil
                     queue:nil
                usingBlock:^(NSNotification* /*note*/) {
                  if (auto self = weak_impl.lock();
                      self != nullptr && self->alive.load(std::memory_order_acquire)) {
                    self->ResetAllKeys();
                  }
                }];
    resign_key_obs = [NSNotificationCenter.defaultCenter
        addObserverForName:NSWindowDidResignKeyNotification
                    object:nil
                     queue:nil
                usingBlock:^(NSNotification* /*note*/) {
                  if (auto self = weak_impl.lock();
                      self != nullptr && self->alive.load(std::memory_order_acquire)) {
                    self->ResetAllKeys();
                  }
                }];

    if (cfg_copy.enable_gc_keyboard) {
      notif_queue = [[NSOperationQueue alloc] init];
      notif_queue.maxConcurrentOperationCount = 1;
      notif_queue.name = @"com.xello.hid.keyboard.notifications";

      conn_obs = [NSNotificationCenter.defaultCenter
          addObserverForName:GCKeyboardDidConnectNotification
                      object:nil
                       queue:notif_queue
                  usingBlock:^(NSNotification* note) {
                    if (auto self = weak_impl.lock();
                        self != nullptr && self->alive.load(std::memory_order_acquire) &&
                        [note.object isKindOfClass:[GCKeyboard class]]) {
                      self->AttachGCKeyboard(static_cast<GCKeyboard*>(note.object));
                    }
                  }];

      disc_obs = [NSNotificationCenter.defaultCenter
          addObserverForName:GCKeyboardDidDisconnectNotification
                      object:nil
                       queue:notif_queue
                  usingBlock:^(NSNotification* note) {
                    if (auto self = weak_impl.lock();
                        self != nullptr && self->alive.load(std::memory_order_acquire)) {
                      GCKeyboard* kb = [note.object isKindOfClass:[GCKeyboard class]]
                                           ? static_cast<GCKeyboard*>(note.object)
                                           : nil;
                      self->DetachGCKeyboard(kb);
                    }
                  }];
    }

    bool aborted = false;
    {
      std::scoped_lock lock(impl_->mutex);
      if (!impl_->alive.load(std::memory_order_acquire)) {
        aborted = true;
      } else {
        impl_->appkit_monitor = monitor;
        impl_->resign_active_observer = resign_active_obs;
        impl_->resign_key_observer = resign_key_obs;
        impl_->notification_queue = notif_queue;
        impl_->gc_kb_connect_observer = conn_obs;
        impl_->gc_kb_disconnect_observer = disc_obs;
      }
    }

    if (aborted) {
      if (monitor != nil) {
        [NSEvent removeMonitor:monitor];
      }
      if (resign_active_obs != nil) {
        [NSNotificationCenter.defaultCenter removeObserver:resign_active_obs];
      }
      if (resign_key_obs != nil) {
        [NSNotificationCenter.defaultCenter removeObserver:resign_key_obs];
      }
      if (conn_obs != nil) {
        [NSNotificationCenter.defaultCenter removeObserver:conn_obs];
      }
      if (disc_obs != nil) {
        [NSNotificationCenter.defaultCenter removeObserver:disc_obs];
      }
      if (notif_queue != nil && [NSOperationQueue currentQueue] != notif_queue) {
        [notif_queue waitUntilAllOperationsAreFinished];
      }
      return false;
    }

    if (cfg_copy.enable_gc_keyboard) {
      if (GCKeyboard* coalesced = [GCKeyboard coalescedKeyboard]; coalesced != nil) {
        impl_->AttachGCKeyboard(coalesced);
      }
    }
  }

  XELLO_LOG_INFO(base::LogCategory::kHid, "KeyboardDriver initialized (enabled={})", IsEnabled());
  return true;
}

void KeyboardDriver::Shutdown() {
  if (!impl_->initialized.exchange(false, std::memory_order_acq_rel)) {
    return;
  }

  impl_->alive.store(false, std::memory_order_release);

  @autoreleasepool {
    id monitor = nil;
    id resign_active_obs = nil;
    id resign_key_obs = nil;
    id conn_obs = nil;
    id disc_obs = nil;
    NSOperationQueue* notif_q = nil;

    {
      std::scoped_lock lock(impl_->mutex);
      monitor = impl_->appkit_monitor;
      impl_->appkit_monitor = nil;
      resign_active_obs = impl_->resign_active_observer;
      impl_->resign_active_observer = nil;
      resign_key_obs = impl_->resign_key_observer;
      impl_->resign_key_observer = nil;
      conn_obs = impl_->gc_kb_connect_observer;
      impl_->gc_kb_connect_observer = nil;
      disc_obs = impl_->gc_kb_disconnect_observer;
      impl_->gc_kb_disconnect_observer = nil;
      notif_q = impl_->notification_queue;
      impl_->notification_queue = nil;
    }

    if (monitor != nil) {
      [NSEvent removeMonitor:monitor];
    }
    if (resign_active_obs != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:resign_active_obs];
    }
    if (resign_key_obs != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:resign_key_obs];
    }
    if (conn_obs != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:conn_obs];
    }
    if (disc_obs != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:disc_obs];
    }
    if (notif_q != nil && [NSOperationQueue currentQueue] != notif_q) {
      [notif_q waitUntilAllOperationsAreFinished];
    }

    impl_->DetachGCKeyboard(nil);
  }

  for (auto& word : impl_->key_bits) {
    word.store(0U, std::memory_order_release);
  }
  impl_->last_guide_pressed.store(false, std::memory_order_release);
  {
    std::scoped_lock lock(impl_->mutex);
    impl_->keystroke_synth.Reset();
  }
  impl_->atomic_slot.Reset();
}

bool KeyboardDriver::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

bool KeyboardDriver::SetKeyState(std::uint16_t mac_key_code, bool pressed) {
  return impl_->SetKeyState(mac_key_code, pressed);
}

bool KeyboardDriver::HandleAppKitKeyEvent(const void* ns_event) {
  if (ns_event == nullptr) {
    return false;
  }
  @autoreleasepool {
    auto* event = (__bridge NSEvent*)ns_event;
    return impl_->HandleNSEvent(event);
  }
}

bool KeyboardDriver::HandleGCKeyCode(std::int64_t gc_key_code, bool pressed) {
  const std::uint16_t mac_vk = TranslateGCKeyCodeToMacVK(static_cast<GCKeyCode>(gc_key_code));
  if (mac_vk == mac_vk_unbound) {
    return false;
  }
  return SetKeyState(mac_vk, pressed);
}

void KeyboardDriver::ResetAllKeys() { impl_->ResetAllKeys(); }

bool KeyboardDriver::IsKeyPressed(std::uint16_t mac_key_code) const noexcept {
  return impl_->TestKeyBit(mac_key_code);
}

bool KeyboardDriver::IsGuidePressed() const noexcept {
  return impl_->last_guide_pressed.load(std::memory_order_acquire);
}

InputResult KeyboardDriver::GetState(XInputState* out_state,
                                     std::uint64_t* out_sample_timestamp_ns) const noexcept {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (!impl_->enabled.load(std::memory_order_acquire)) {
    return InputResult::kDeviceNotConnected;
  }
  const GamepadSlotSnapshot snap = impl_->atomic_slot.ReadSnapshot();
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
  impl_->enabled.store(enabled, std::memory_order_release);
  try {
    impl_->RecomputeAndPublish();
  } catch (const std::exception& err) {
    (void)std::fputs("KeyboardDriver::SetEnabled suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("KeyboardDriver::SetEnabled suppressed unknown exception\n", stderr);
  }
}

bool KeyboardDriver::IsEnabled() const noexcept {
  return impl_->enabled.load(std::memory_order_acquire);
}

void KeyboardDriver::SetBindings(const KeyboardBindings& bindings) {
  {
    std::scoped_lock lock(impl_->mutex);
    impl_->config.bindings = bindings;
  }
  impl_->RecomputeAndPublish();
}

KeyboardBindings KeyboardDriver::GetBindings() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->config.bindings;
}

void KeyboardDriver::SetMappingConfig(const GamepadMappingConfig& config) {
  {
    std::scoped_lock lock(impl_->mutex);
    impl_->config.mapping = config;
  }
  impl_->RecomputeAndPublish();
}

GamepadMappingConfig KeyboardDriver::GetMappingConfig() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->config.mapping;
}

void KeyboardDriver::SetGuideButtonCallback(GuideButtonCallback callback) {
  std::scoped_lock lock(impl_->mutex);
  impl_->guide_callback = std::move(callback);
}

void KeyboardDriver::SetKeystrokeCallback(KeystrokeEmitCallback callback) {
  std::scoped_lock lock(impl_->mutex);
  impl_->keystroke_callback = std::move(callback);
}

void KeyboardDriver::SetKeystrokeRepeatConfig(const KeystrokeRepeatConfig& config) {
  std::scoped_lock lock(impl_->mutex);
  impl_->keystroke_synth.SetRepeatConfig(config);
}

KeystrokeRepeatConfig KeyboardDriver::GetKeystrokeRepeatConfig() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->keystroke_synth.repeat_config();
}

bool KeyboardDriver::PollRepeatKeystroke(std::uint64_t now_ns, XInputKeystroke* out_keystroke) {
  if (out_keystroke == nullptr || !impl_->enabled.load(std::memory_order_acquire)) {
    return false;
  }
  std::scoped_lock lock(impl_->mutex);
  return impl_->keystroke_synth.PollRepeat(0U, now_ns, out_keystroke);
}

RawGamepadSample KeyboardDriver::SampleCurrentState() const noexcept {
  KeyboardBindings bindings_copy{};
  {
    std::scoped_lock lock(impl_->mutex);
    bindings_copy = impl_->config.bindings;
  }
  return impl_->BuildSampleLocked(bindings_copy);
}

bool KeyboardDriver::DispatchSyntheticAppKitKeyEventForTesting(std::uint16_t mac_key_code,
                                                               bool key_down,
                                                               bool command_modifier) {
  @autoreleasepool {
    const NSEventModifierFlags mods = command_modifier ? NSEventModifierFlagCommand : 0;
    NSEvent* event = [NSEvent keyEventWithType:(key_down ? NSEventTypeKeyDown : NSEventTypeKeyUp)
                                      location:NSZeroPoint
                                 modifierFlags:mods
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

void KeyboardDriver::PostResignNotificationForTesting(bool window_resign) {
  @autoreleasepool {
    NSNotificationName name =
        window_resign ? NSWindowDidResignKeyNotification : NSApplicationDidResignActiveNotification;
    [NSNotificationCenter.defaultCenter postNotificationName:name object:nil];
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

}  // namespace xello::hid
