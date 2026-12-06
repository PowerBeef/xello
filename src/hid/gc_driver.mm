// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/hid/gc_driver.h"

#include "xello/base/clock.h"
#include "xello/base/logging.h"

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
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

[[nodiscard]] std::string ToStdString(NSString* str) {
  if (str == nil) {
    return {};
  }
  const char* utf8 = [str UTF8String];
  return utf8 != nullptr ? std::string(utf8) : std::string{};
}

[[nodiscard]] bool ContainsAsciiCaseInsensitive(std::string_view haystack,
                                                std::string_view needle) noexcept {
  if (needle.empty() || haystack.size() < needle.size()) {
    return false;
  }
  const auto to_lower = [](unsigned char ch) noexcept -> unsigned char {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<unsigned char>(ch + ('a' - 'A')) : ch;
  };
  for (std::size_t i = 0U; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0U; j < needle.size(); ++j) {
      if (to_lower(static_cast<unsigned char>(haystack[i + j])) !=
          to_lower(static_cast<unsigned char>(needle[j]))) {
        match = false;
        break;
      }
    }
    if (match) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] ControllerKind ClassifyController(GCController* controller) {
  if (controller == nil) {
    return ControllerKind::kUnknown;
  }
  GCExtendedGamepad* extended = controller.extendedGamepad;
  const bool is_xbox = (extended != nil && [extended isKindOfClass:[GCXboxGamepad class]]) ||
                       (controller.productCategory != nil &&
                        [controller.productCategory isEqualToString:GCProductCategoryXboxOne]);
  const bool is_ds = (extended != nil && [extended isKindOfClass:[GCDualSenseGamepad class]]) ||
                     (controller.productCategory != nil &&
                      [controller.productCategory isEqualToString:GCProductCategoryDualSense]);
  const bool is_ds4 = (extended != nil && [extended isKindOfClass:[GCDualShockGamepad class]]) ||
                      (controller.productCategory != nil &&
                       [controller.productCategory isEqualToString:GCProductCategoryDualShock4]);
  return GCInputDriver::ClassifyControllerMetadata(is_xbox, is_ds, is_ds4, extended != nil,
                                                   ToStdString(controller.productCategory),
                                                   ToStdString(controller.vendorName));
}

[[nodiscard]] CHHapticPattern* CreateContinuousRumblePattern(float base_sharpness,
                                                             NSError* __autoreleasing* out_error) {
  const float clamped_sharp =
      std::isfinite(base_sharpness) ? std::clamp(base_sharpness, 0.0f, 1.0f) : 0.5f;
  CHHapticEventParameter* intensity_param =
      [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity
                                                    value:1.0f];
  CHHapticEventParameter* sharpness_param =
      [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness
                                                    value:clamped_sharp];
  CHHapticEvent* continuous_event = [[CHHapticEvent alloc]
      initWithEventType:CHHapticEventTypeHapticContinuous
             parameters:@[ intensity_param, sharpness_param ]
           relativeTime:0.0
               duration:static_cast<NSTimeInterval>(GCHapticDurationInfinite)];
  return [[CHHapticPattern alloc] initWithEvents:@[ continuous_event ]
                                      parameters:@[]
                                           error:out_error];
}

[[nodiscard]] NSArray<CHHapticDynamicParameter*>* CreateRumbleDynamicParameters(
    float intensity, float sharpness, float base_sharpness) {
  const float clamped_intensity =
      std::isfinite(intensity) ? std::clamp(intensity, 0.0f, 1.0f) : 0.0f;
  const float clamped_sharpness =
      std::isfinite(sharpness) ? std::clamp(sharpness, 0.0f, 1.0f) : base_sharpness;
  const float sharpness_delta = std::clamp(clamped_sharpness - base_sharpness, -1.0f, 1.0f);

  CHHapticDynamicParameter* intensity_param = [[CHHapticDynamicParameter alloc]
      initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                    value:clamped_intensity
             relativeTime:0.0];
  CHHapticDynamicParameter* sharpness_param = [[CHHapticDynamicParameter alloc]
      initWithParameterID:CHHapticDynamicParameterIDHapticSharpnessControl
                    value:sharpness_delta
             relativeTime:0.0];
  return @[ intensity_param, sharpness_param ];
}

[[nodiscard]] GCControllerButtonInput* ResolveHomeButton(GCController* controller) {
  if (controller == nil) {
    return nil;
  }
  GCControllerButtonInput* profile_home =
      controller.physicalInputProfile.buttons[GCInputButtonHome];
  if (profile_home != nil) {
    return profile_home;
  }
  return controller.extendedGamepad.buttonHome;
}

[[nodiscard]] RawGamepadSample ExtractRawSampleFromController(GCController* controller,
                                                              ControllerKind kind) {
  RawGamepadSample sample{};
  sample.kind = kind;
  if (controller == nil) {
    return sample;
  }

  GCExtendedGamepad* gp = controller.extendedGamepad;
  if (gp == nil) {
    return sample;
  }

  std::uint16_t buttons = 0U;
  if (gp.dpad.up.isPressed) {
    buttons |= xinput_button_dpad_up;
  }
  if (gp.dpad.down.isPressed) {
    buttons |= xinput_button_dpad_down;
  }
  if (gp.dpad.left.isPressed) {
    buttons |= xinput_button_dpad_left;
  }
  if (gp.dpad.right.isPressed) {
    buttons |= xinput_button_dpad_right;
  }
  if (gp.buttonMenu.isPressed) {
    buttons |= xinput_button_start;
  }
  if (gp.buttonOptions != nil && gp.buttonOptions.isPressed) {
    buttons |= xinput_button_back;
  }
  if (gp.leftThumbstickButton != nil && gp.leftThumbstickButton.isPressed) {
    buttons |= xinput_button_left_thumb;
  }
  if (gp.rightThumbstickButton != nil && gp.rightThumbstickButton.isPressed) {
    buttons |= xinput_button_right_thumb;
  }
  if (gp.leftShoulder.isPressed) {
    buttons |= xinput_button_left_shoulder;
  }
  if (gp.rightShoulder.isPressed) {
    buttons |= xinput_button_right_shoulder;
  }
  if (gp.buttonA.isPressed) {
    buttons |= xinput_button_a;
  }
  if (gp.buttonB.isPressed) {
    buttons |= xinput_button_b;
  }
  if (gp.buttonX.isPressed) {
    buttons |= xinput_button_x;
  }
  if (gp.buttonY.isPressed) {
    buttons |= xinput_button_y;
  }

  GCControllerButtonInput* home_btn = ResolveHomeButton(controller);
  sample.guide_pressed = (home_btn != nil && home_btn.isPressed);
  if (sample.guide_pressed) {
    buttons |= xinput_button_guide;
  }

  if ([gp isKindOfClass:[GCXboxGamepad class]]) {
    auto* xbox = static_cast<GCXboxGamepad*>(gp);
    if (xbox.paddleButton1 != nil && xbox.paddleButton1.isPressed) {
      sample.elite_paddles |= 0x01U;
    }
    if (xbox.paddleButton2 != nil && xbox.paddleButton2.isPressed) {
      sample.elite_paddles |= 0x02U;
    }
    if (xbox.paddleButton3 != nil && xbox.paddleButton3.isPressed) {
      sample.elite_paddles |= 0x04U;
    }
    if (xbox.paddleButton4 != nil && xbox.paddleButton4.isPressed) {
      sample.elite_paddles |= 0x08U;
    }
    sample.share_pressed = (xbox.buttonShare != nil && xbox.buttonShare.isPressed);
  } else if ([gp isKindOfClass:[GCDualSenseGamepad class]]) {
    auto* ds = static_cast<GCDualSenseGamepad*>(gp);
    sample.touchpad_pressed = (ds.touchpadButton != nil && ds.touchpadButton.isPressed);
  } else if ([gp isKindOfClass:[GCDualShockGamepad class]]) {
    auto* ds4 = static_cast<GCDualShockGamepad*>(gp);
    sample.touchpad_pressed = (ds4.touchpadButton != nil && ds4.touchpadButton.isPressed);
  }

  sample.buttons = buttons;
  sample.left_stick_x = gp.leftThumbstick.xAxis.value;
  sample.left_stick_y = gp.leftThumbstick.yAxis.value;
  sample.right_stick_x = gp.rightThumbstick.xAxis.value;
  sample.right_stick_y = gp.rightThumbstick.yAxis.value;
  sample.left_trigger = gp.leftTrigger.value;
  sample.right_trigger = gp.rightTrigger.value;
  return sample;
}

// Internal actuator seam separating CoreHaptics Objective-C engine calls from the continuous
// dual-motor rumble state machine and async haptics queue dispatch.
class IHapticEngineAdapter {
 public:
  virtual ~IHapticEngineAdapter() = default;
  virtual void SetHandlers(std::function<void(bool permanent)> on_stopped,
                           std::function<void()> on_reset) = 0;
  virtual bool RebuildContinuousPlayer(float base_sharpness) = 0;
  virtual bool StartEngine() = 0;
  virtual bool StartPlayer() = 0;
  virtual bool SendDynamicParameters(float intensity, float sharpness, float base_sharpness) = 0;
  virtual void StopAndClear() = 0;
  [[nodiscard]] virtual bool HasPlayer() const noexcept = 0;
};

class CoreHapticsEngineAdapter final : public IHapticEngineAdapter {
 public:
  explicit CoreHapticsEngineAdapter(CHHapticEngine* engine) : engine_(engine) {
    if (engine_ != nil) {
      engine_.playsHapticsOnly = YES;
      engine_.autoShutdownEnabled = NO;
    }
  }

  ~CoreHapticsEngineAdapter() override { StopAndClear(); }

  void SetHandlers(std::function<void(bool permanent)> on_stopped,
                   std::function<void()> on_reset) override {
    if (engine_ == nil) {
      return;
    }
    auto stopped_cb = std::make_shared<std::function<void(bool)>>(std::move(on_stopped));
    auto reset_cb = std::make_shared<std::function<void()>>(std::move(on_reset));
    engine_.stoppedHandler = ^(CHHapticEngineStoppedReason reason) {
      @autoreleasepool {
        const bool permanent = (reason == CHHapticEngineStoppedReasonGameControllerDisconnect ||
                                reason == CHHapticEngineStoppedReasonEngineDestroyed);
        if (*stopped_cb) {
          (*stopped_cb)(permanent);
        }
      }
    };
    engine_.resetHandler = ^{
      @autoreleasepool {
        if (*reset_cb) {
          (*reset_cb)();
        }
      }
    };
  }

  bool RebuildContinuousPlayer(float base_sharpness) override {
    if (engine_ == nil) {
      return false;
    }
    @autoreleasepool {
      NSError* err = nil;
      CHHapticPattern* pattern = CreateContinuousRumblePattern(base_sharpness, &err);
      id<CHHapticAdvancedPatternPlayer> player =
          pattern != nil ? [engine_ createAdvancedPlayerWithPattern:pattern error:&err] : nil;
      if (player == nil) {
        return false;
      }
      player.loopEnabled = YES;
      pattern_ = pattern;
      player_ = player;
      return true;
    }
  }

  bool StartEngine() override {
    @autoreleasepool {
      NSError* err = nil;
      return engine_ != nil && [engine_ startAndReturnError:&err] == YES;
    }
  }

  bool StartPlayer() override {
    @autoreleasepool {
      NSError* err = nil;
      return player_ != nil && [player_ startAtTime:CHHapticTimeImmediate error:&err] == YES;
    }
  }

  bool SendDynamicParameters(float intensity, float sharpness, float base_sharpness) override {
    if (player_ == nil) {
      return false;
    }
    @autoreleasepool {
      NSArray<CHHapticDynamicParameter*>* params =
          CreateRumbleDynamicParameters(intensity, sharpness, base_sharpness);
      NSError* err = nil;
      return [player_ sendParameters:params atTime:CHHapticTimeImmediate error:&err] == YES;
    }
  }

  void StopAndClear() override {
    @autoreleasepool {
      if (player_ != nil) {
        NSError* err = nil;
        [player_ stopAtTime:CHHapticTimeImmediate error:&err];
        player_ = nil;
      }
      if (engine_ != nil) {
        engine_.stoppedHandler = ^(CHHapticEngineStoppedReason /*reason*/) {
        };
        engine_.resetHandler = ^{
        };
        [engine_ stopWithCompletionHandler:nil];
        engine_ = nil;
      }
      pattern_ = nil;
    }
  }

  [[nodiscard]] bool HasPlayer() const noexcept override { return player_ != nil; }

 private:
  CHHapticEngine* engine_ = nil;
  CHHapticPattern* pattern_ = nil;
  id<CHHapticAdvancedPatternPlayer> player_ = nil;
};

struct SyntheticChannelLog {
  std::mutex mutex;
  std::uint32_t engine_starts = 0U;
  std::uint32_t player_starts = 0U;
  std::uint32_t player_rebuilds = 0U;
  std::uint32_t dynamic_updates = 0U;
  float last_intensity = 0.0f;
};

class SyntheticHapticEngineAdapter final : public IHapticEngineAdapter {
 public:
  explicit SyntheticHapticEngineAdapter(std::shared_ptr<SyntheticChannelLog> log)
      : log_(std::move(log)) {}

  void SetHandlers(std::function<void(bool permanent)> on_stopped,
                   std::function<void()> on_reset) override {
    on_stopped_ = std::move(on_stopped);
    on_reset_ = std::move(on_reset);
  }

  bool RebuildContinuousPlayer(float base_sharpness) override {
    @autoreleasepool {
      NSError* err = nil;
      CHHapticPattern* pattern = CreateContinuousRumblePattern(base_sharpness, &err);
      if (pattern == nil) {
        return false;
      }
    }
    has_player_ = true;
    std::scoped_lock lock(log_->mutex);
    ++log_->player_rebuilds;
    return true;
  }

  bool StartEngine() override {
    std::scoped_lock lock(log_->mutex);
    ++log_->engine_starts;
    return true;
  }

  bool StartPlayer() override {
    if (fail_next_start_player_.exchange(false, std::memory_order_acq_rel)) {
      return false;
    }
    std::scoped_lock lock(log_->mutex);
    ++log_->player_starts;
    return true;
  }

  bool SendDynamicParameters(float intensity, float sharpness, float base_sharpness) override {
    @autoreleasepool {
      NSArray<CHHapticDynamicParameter*>* params =
          CreateRumbleDynamicParameters(intensity, sharpness, base_sharpness);
      if (params.count != 2U) {
        return false;
      }
    }
    std::scoped_lock lock(log_->mutex);
    ++log_->dynamic_updates;
    log_->last_intensity = intensity;
    return true;
  }

  void StopAndClear() override {
    has_player_ = false;
    on_stopped_ = nullptr;
    on_reset_ = nullptr;
  }

  [[nodiscard]] bool HasPlayer() const noexcept override { return has_player_; }

  void SimulateReset(bool permanent_stop) {
    if (permanent_stop) {
      if (on_stopped_) {
        on_stopped_(true);
      }
    } else if (on_reset_) {
      on_reset_();
    }
  }

  void FailNextStartPlayer() noexcept {
    fail_next_start_player_.store(true, std::memory_order_release);
  }

 private:
  std::shared_ptr<SyntheticChannelLog> log_;
  std::function<void(bool permanent)> on_stopped_;
  std::function<void()> on_reset_;
  std::atomic<bool> fail_next_start_player_{false};
  bool has_player_ = false;
};

// Persistent continuous haptic motor channel backed by HapticMotorStateMachine +
// IHapticEngineAdapter modulated exclusively through CHHapticDynamicParameter.
class HapticMotorChannel {
 public:
  struct SyncedState {
    std::mutex mutex;
    HapticMotorStateMachine fsm;
  };

  HapticMotorChannel() = default;
  ~HapticMotorChannel() { Teardown(); }

  HapticMotorChannel(const HapticMotorChannel&) = delete;
  HapticMotorChannel& operator=(const HapticMotorChannel&) = delete;

  bool SetupWithAdapter(std::unique_ptr<IHapticEngineAdapter> adapter, float base_sharpness) {
    Teardown();
    if (adapter == nullptr) {
      return false;
    }
    state_ = std::make_shared<SyncedState>();
    state_->fsm.Reset(base_sharpness);
    std::weak_ptr<SyncedState> weak_state = state_;

    adapter->SetHandlers(
        [weak_state](bool permanent) {
          if (auto s = weak_state.lock()) {
            std::scoped_lock lock(s->mutex);
            s->fsm.OnEngineStopped(permanent);
          }
        },
        [weak_state]() {
          if (auto s = weak_state.lock()) {
            std::scoped_lock lock(s->mutex);
            s->fsm.OnEngineReset();
          }
        });

    adapter_ = std::move(adapter);
    if (!RebuildPlayer()) {
      Teardown();
      return false;
    }
    return true;
  }

  bool Setup(GCDeviceHaptics* haptics, GCHapticsLocality locality, float base_sharpness) {
    if (haptics == nil || locality == nil) {
      return false;
    }
    CHHapticEngine* engine = [haptics createEngineWithLocality:locality];
    if (engine == nil) {
      return false;
    }
    return SetupWithAdapter(std::make_unique<CoreHapticsEngineAdapter>(engine), base_sharpness);
  }

  void ApplyIntensity(float intensity, float sharpness) {
    if (adapter_ == nullptr || state_ == nullptr) {
      return;
    }
    HapticMotorAction action{};
    float base_sharp = default_left_rumble_sharpness;
    {
      std::scoped_lock lock(state_->mutex);
      action = state_->fsm.PlanUpdate(intensity, sharpness, adapter_->HasPlayer());
      base_sharp = state_->fsm.base_sharpness();
    }
    if (!action.should_send_params) {
      return;
    }
    if (action.should_rebuild_player && !RebuildPlayer()) {
      return;
    }
    if (action.should_start_engine) {
      if (!adapter_->StartEngine()) {
        return;
      }
      std::scoped_lock lock(state_->mutex);
      state_->fsm.MarkEngineStarted();
    }
    if (action.should_start_player) {
      if (!adapter_->StartPlayer()) {
        std::scoped_lock lock(state_->mutex);
        state_->fsm.MarkSendFailed();
        return;
      }
      std::scoped_lock lock(state_->mutex);
      state_->fsm.MarkPlayerStarted();
    }
    const float applied_sharpness = base_sharp + action.sharpness_delta;
    if (!adapter_->SendDynamicParameters(action.intensity, applied_sharpness, base_sharp)) {
      std::scoped_lock lock(state_->mutex);
      state_->fsm.MarkSendFailed();
      return;
    }
    std::scoped_lock lock(state_->mutex);
    state_->fsm.MarkParamsSent(action.intensity, applied_sharpness);
  }

  void Teardown() {
    if (state_ != nullptr) {
      std::scoped_lock lock(state_->mutex);
      state_->fsm.OnEngineStopped(true);
    }
    if (adapter_ != nullptr) {
      adapter_->StopAndClear();
      adapter_.reset();
    }
    state_.reset();
  }

  [[nodiscard]] bool IsAvailable() const noexcept {
    return adapter_ != nullptr && adapter_->HasPlayer();
  }

  [[nodiscard]] IHapticEngineAdapter* adapter() const noexcept { return adapter_.get(); }

 private:
  bool RebuildPlayer() {
    if (adapter_ == nullptr || state_ == nullptr) {
      return false;
    }
    float base_sharp = default_left_rumble_sharpness;
    {
      std::scoped_lock lock(state_->mutex);
      base_sharp = state_->fsm.base_sharpness();
    }
    if (!adapter_->RebuildContinuousPlayer(base_sharp)) {
      return false;
    }
    std::scoped_lock lock(state_->mutex);
    state_->fsm.MarkPlayerReady();
    return true;
  }

  std::unique_ptr<IHapticEngineAdapter> adapter_;
  std::shared_ptr<SyncedState> state_;
};

// Unique queue-specific keys used with dispatch_queue_set_specific / dispatch_get_specific
// (context value = Impl*) to avoid self-deadlock when Shutdown() is invoked from a callback.
const char k_handler_queue_specific_key = 0;
const char k_haptics_queue_specific_key = 0;

struct ControllerHapticsBundle {
  mutable std::mutex mutex;
  bool torn_down = false;
  bool dual_handle = false;
  HapticMotorChannel left_handle;
  HapticMotorChannel right_handle;
  HapticMotorChannel left_trigger;
  HapticMotorChannel right_trigger;

  // Latest-wins coalescing mailbox guarded strictly by `pending_mutex` (never held across
  // CoreHaptics IPC) so rapid 60 Hz XamInputSetState bursts collapse onto a single queued drain.
  mutable std::mutex pending_mutex;
  bool rumble_dirty = false;
  bool rumble_drain_scheduled = false;
  HapticRumbleCommand pending_rumble{};
  bool trigger_override_dirty = false;
  float pending_left_trigger = 0.0f;
  float pending_right_trigger = 0.0f;
  std::uint64_t coalesced_updates = 0U;
  std::uint64_t scheduled_dispatches = 0U;

  std::shared_ptr<SyntheticChannelLog> left_log;
  std::shared_ptr<SyntheticChannelLog> right_log;
  std::shared_ptr<SyntheticChannelLog> left_trigger_log;
  std::shared_ptr<SyntheticChannelLog> right_trigger_log;

  [[nodiscard]] bool EnqueueRumbleUpdate(const HapticRumbleCommand& cmd) {
    std::scoped_lock lock(pending_mutex);
    pending_rumble = cmd;
    rumble_dirty = true;
    if (rumble_drain_scheduled) {
      ++coalesced_updates;
      return false;
    }
    rumble_drain_scheduled = true;
    ++scheduled_dispatches;
    return true;
  }

  [[nodiscard]] bool EnqueueImpulseTriggerUpdate(float left_intensity, float right_intensity) {
    std::scoped_lock lock(pending_mutex);
    pending_left_trigger = left_intensity;
    pending_right_trigger = right_intensity;
    trigger_override_dirty = true;
    if (rumble_drain_scheduled) {
      ++coalesced_updates;
      return false;
    }
    rumble_drain_scheduled = true;
    ++scheduled_dispatches;
    return true;
  }

  void DrainPendingUpdates() {
    for (;;) {
      @autoreleasepool {
        bool do_rumble = false;
        HapticRumbleCommand rumble_cmd{};
        bool do_triggers = false;
        float lt = 0.0f;
        float rt = 0.0f;
        {
          std::scoped_lock plock(pending_mutex);
          if (!rumble_dirty && !trigger_override_dirty) {
            rumble_drain_scheduled = false;
            return;
          }
          do_rumble = rumble_dirty;
          rumble_cmd = pending_rumble;
          rumble_dirty = false;
          do_triggers = trigger_override_dirty;
          lt = pending_left_trigger;
          rt = pending_right_trigger;
          trigger_override_dirty = false;
        }

        std::scoped_lock haptics_lock(mutex);
        if (torn_down) {
          std::scoped_lock plock(pending_mutex);
          rumble_dirty = false;
          trigger_override_dirty = false;
          rumble_drain_scheduled = false;
          return;
        }
        if (do_rumble) {
          ApplyRumbleLocked(rumble_cmd);
        }
        if (do_triggers) {
          ApplyImpulseTriggersLocked(lt, rt);
        }
      }
    }
  }

  void Setup(GCController* controller, bool enable_haptics) {
    std::scoped_lock lock(mutex);
    if (!torn_down) {
      SetupLocked(controller, enable_haptics);
    }
  }

  void SetupLocked(GCController* controller, bool enable_haptics) {
    TeardownLocked();
    if (!enable_haptics || controller == nil || controller.haptics == nil) {
      return;
    }
    GCDeviceHaptics* h = controller.haptics;
    NSSet<GCHapticsLocality>* locs = h.supportedLocalities;
    if ([locs containsObject:GCHapticsLocalityLeftHandle] &&
        [locs containsObject:GCHapticsLocalityRightHandle]) {
      dual_handle =
          left_handle.Setup(h, GCHapticsLocalityLeftHandle, default_left_rumble_sharpness) &&
          right_handle.Setup(h, GCHapticsLocalityRightHandle, default_right_rumble_sharpness);
    } else {
      (void)left_handle.Setup(h, GCHapticsLocalityDefault, default_left_rumble_sharpness);
    }
    if ([locs containsObject:GCHapticsLocalityLeftTrigger]) {
      (void)left_trigger.Setup(h, GCHapticsLocalityLeftTrigger, default_right_rumble_sharpness);
    }
    if ([locs containsObject:GCHapticsLocalityRightTrigger]) {
      (void)right_trigger.Setup(h, GCHapticsLocalityRightTrigger, default_right_rumble_sharpness);
    }
  }

  void SetupSyntheticLocked(bool dual, bool triggers) {
    TeardownLocked();
    {
      std::scoped_lock plock(pending_mutex);
      rumble_dirty = false;
      trigger_override_dirty = false;
      coalesced_updates = 0U;
      scheduled_dispatches = 0U;
    }
    left_log = std::make_shared<SyntheticChannelLog>();
    (void)left_handle.SetupWithAdapter(std::make_unique<SyntheticHapticEngineAdapter>(left_log),
                                       default_left_rumble_sharpness);
    if (dual) {
      right_log = std::make_shared<SyntheticChannelLog>();
      dual_handle =
          right_handle.SetupWithAdapter(std::make_unique<SyntheticHapticEngineAdapter>(right_log),
                                        default_right_rumble_sharpness);
    }
    if (triggers) {
      left_trigger_log = std::make_shared<SyntheticChannelLog>();
      right_trigger_log = std::make_shared<SyntheticChannelLog>();
      (void)left_trigger.SetupWithAdapter(
          std::make_unique<SyntheticHapticEngineAdapter>(left_trigger_log),
          default_right_rumble_sharpness);
      (void)right_trigger.SetupWithAdapter(
          std::make_unique<SyntheticHapticEngineAdapter>(right_trigger_log),
          default_right_rumble_sharpness);
    }
  }

  void ApplyRumble(const HapticRumbleCommand& cmd) {
    std::scoped_lock lock(mutex);
    if (!torn_down) {
      ApplyRumbleLocked(cmd);
    }
  }

  void ApplyRumbleLocked(const HapticRumbleCommand& cmd) {
    if (dual_handle) {
      left_handle.ApplyIntensity(cmd.left_heavy_intensity, cmd.left_sharpness);
      right_handle.ApplyIntensity(cmd.right_light_intensity, cmd.right_sharpness);
    } else if (left_handle.IsAvailable()) {
      const float blended = std::max(cmd.left_heavy_intensity, cmd.right_light_intensity);
      const float sharp = cmd.right_light_intensity > cmd.left_heavy_intensity ? cmd.right_sharpness
                                                                               : cmd.left_sharpness;
      left_handle.ApplyIntensity(blended, sharp);
    }
    ApplyImpulseTriggersLocked(cmd.left_trigger_intensity, cmd.right_trigger_intensity);
  }

  void ApplyImpulseTriggersLocked(float left_intensity, float right_intensity) {
    left_trigger.ApplyIntensity(left_intensity, default_right_rumble_sharpness);
    right_trigger.ApplyIntensity(right_intensity, default_right_rumble_sharpness);
  }

  void Teardown() {
    {
      std::scoped_lock plock(pending_mutex);
      rumble_dirty = false;
      trigger_override_dirty = false;
      rumble_drain_scheduled = false;
    }
    std::scoped_lock lock(mutex);
    torn_down = true;
    TeardownLocked();
  }

  void TeardownLocked() {
    left_handle.Teardown();
    right_handle.Teardown();
    left_trigger.Teardown();
    right_trigger.Teardown();
    dual_handle = false;
  }
};

struct ControllerSlotMeta {
  GCController* controller = nil;
  ConnectedControllerInfo info{};
  XInputVibration last_vibration{};
  bool last_guide_pressed = false;
  KeystrokeSynthesizer keystroke_synth{};
  std::shared_ptr<ControllerHapticsBundle> haptics;
};

}  // namespace

struct GCInputDriver::Impl : public std::enable_shared_from_this<GCInputDriver::Impl> {
  std::atomic<bool> alive{true};
  std::atomic<bool> initialized{false};
  std::atomic<bool> rumble_enabled{true};

  std::array<AtomicGamepadSlot, max_input_users> atomic_slots{};
  std::array<AtomicGamepadSlot, max_input_users> raw_atomic_slots{};

  mutable std::mutex mutex;
  GCDriverConfig config{};
  KeystrokeRepeatConfig repeat_config{};
  std::array<ControllerSlotMeta, max_input_users> meta{};
  GuideButtonCallback guide_callback;
  GuideSettingsChangedCallback guide_settings_callback;
  ControllerConnectionCallback connection_callback;
  GamepadKeystrokeCallback keystroke_callback;

  // Objective-C ARC objects guarded by `mutex` (snapshot under lock, use outside).
  dispatch_queue_t handler_queue = nil;
  dispatch_queue_t haptics_queue = nil;
  NSOperationQueue* notification_queue = nil;
  id connect_observer = nil;
  id disconnect_observer = nil;
  GCControllerHomeButtonSettingsManager* home_settings_manager = nil;

  explicit Impl(GCDriverConfig cfg) : config(cfg) {
    rumble_enabled.store(cfg.rumble.enabled && cfg.enable_haptics, std::memory_order_release);
    for (std::uint32_t i = 0U; i < max_input_users; ++i) {
      meta[i].info.user_index = i;
    }
  }

  void PublishControllerState(std::uint32_t slot_index, GCController* controller) {
    if (!alive.load(std::memory_order_acquire) || slot_index >= max_input_users ||
        controller == nil) {
      return;
    }

    GamepadMappingConfig mapping_copy{};
    ControllerKind kind = ControllerKind::kUnknown;
    GuideButtonCallback guide_cb;
    bool notify_guide = false;
    bool guide_now = false;

    {
      std::scoped_lock lock(mutex);
      auto& slot_meta = meta[slot_index];
      if (slot_meta.controller != controller) {
        return;
      }
      mapping_copy = config.mapping;
      kind = slot_meta.info.kind;
    }

    const RawGamepadSample raw = ExtractRawSampleFromController(controller, kind);
    const XInputGamepad xinput = ConvertRawSampleToXInputGamepad(raw, mapping_copy);
    GamepadMappingConfig raw_mapping = mapping_copy;
    raw_mapping.left_deadzone = 0;
    raw_mapping.right_deadzone = 0;
    raw_mapping.trigger_threshold = 0U;
    raw_mapping.deadzone_mode = DeadzoneMode::kNone;
    raw_mapping.left_outer_deadzone = 0;
    raw_mapping.right_outer_deadzone = 0;
    raw_mapping.left_response_exponent = default_response_exponent;
    raw_mapping.right_response_exponent = default_response_exponent;
    raw_mapping.trigger_response_exponent = default_response_exponent;
    const XInputGamepad raw_xinput = ConvertRawSampleToXInputGamepad(raw, raw_mapping);
    const std::uint64_t now_ns = xello::base::QueryHostUptimeNs();

    (void)raw_atomic_slots[slot_index].Publish(raw_xinput, true, raw.guide_pressed, kind, now_ns);
    (void)atomic_slots[slot_index].Publish(xinput, true, raw.guide_pressed, kind, now_ns);

    std::array<XInputKeystroke, 24U> emitted{};
    std::size_t emitted_count = 0U;
    GamepadKeystrokeCallback ks_cb;

    {
      std::scoped_lock lock(mutex);
      auto& slot_meta = meta[slot_index];
      if (slot_meta.controller == controller) {
        emitted_count = slot_meta.keystroke_synth.ProcessGamepadState(
            static_cast<std::uint8_t>(slot_index), xinput, mapping_copy.trigger_threshold, now_ns,
            emitted.data(), emitted.size(), /*include_triggers_and_sticks=*/true);

        if (emitted_count > 0U && keystroke_callback) {
          ks_cb = keystroke_callback;
        }

        if (slot_meta.last_guide_pressed != raw.guide_pressed) {
          slot_meta.last_guide_pressed = raw.guide_pressed;
          guide_now = raw.guide_pressed;
          notify_guide = static_cast<bool>(guide_callback);
          guide_cb = guide_callback;
        }
      }
    }

    if (ks_cb) {
      for (std::size_t i = 0U; i < emitted_count; ++i) {
        ks_cb(emitted[i]);
      }
    }

    if (notify_guide && guide_cb) {
      guide_cb(slot_index, guide_now);
    }
  }

  void HandleGuideButtonEdge(std::uint32_t slot_index, bool pressed,
                             GCController* expected_controller = nil) {
    if (!alive.load(std::memory_order_acquire) || slot_index >= max_input_users) {
      return;
    }

    GuideButtonCallback guide_cb;
    bool changed = false;
    {
      std::scoped_lock lock(mutex);
      auto& slot_meta = meta[slot_index];
      if (!slot_meta.info.connected ||
          (expected_controller != nil && slot_meta.controller != expected_controller)) {
        return;
      }
      if (slot_meta.last_guide_pressed != pressed) {
        slot_meta.last_guide_pressed = pressed;
        changed = true;
        guide_cb = guide_callback;
      }
    }

    if (changed && guide_cb) {
      guide_cb(slot_index, pressed);
    }
  }

  std::int32_t AttachController(GCController* controller) {
    if (controller == nil || controller.extendedGamepad == nil) {
      return -1;
    }

    std::int32_t assigned_slot = -1;
    ConnectedControllerInfo info_copy{};
    ControllerConnectionCallback conn_cb;
    std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
    dispatch_queue_t handler_q = nil;
    dispatch_queue_t haptics_q = nil;
    bool enable_haptics = false;
    bool enable_guide_capture = false;

    {
      std::scoped_lock lock(mutex);
      if (!alive.load(std::memory_order_acquire)) {
        return -1;
      }
      // Avoid double-attaching the same GCController instance.
      for (std::uint32_t i = 0U; i < max_input_users; ++i) {
        if (meta[i].controller == controller) {
          return static_cast<std::int32_t>(i);
        }
      }
      for (std::uint32_t i = 0U; i < max_input_users; ++i) {
        if (meta[i].controller == nil) {
          assigned_slot = static_cast<std::int32_t>(i);
          break;
        }
      }
      if (assigned_slot < 0) {
        XELLO_LOG_WARN(base::LogCategory::kHid,
                       "Ignoring controller '{}': all {} player slots occupied",
                       ToStdString(controller.vendorName), max_input_users);
        return -1;
      }

      const auto slot_idx = static_cast<std::uint32_t>(assigned_slot);
      auto& slot_meta = meta[slot_idx];
      slot_meta.controller = controller;
      slot_meta.last_vibration = XInputVibration{};
      slot_meta.last_guide_pressed = false;
      slot_meta.keystroke_synth.Reset();
      slot_meta.keystroke_synth.SetRepeatConfig(repeat_config);

      ConnectedControllerInfo info{};
      info.user_index = slot_idx;
      info.connected = true;
      info.kind = ClassifyController(controller);
      info.vendor_name = ToStdString(controller.vendorName);
      if (info.vendor_name.empty()) {
        info.vendor_name = std::string(ControllerKindName(info.kind));
      }
      info.product_category = ToStdString(controller.productCategory);
      info.has_home_button = (ResolveHomeButton(controller) != nil);

      if ([controller.extendedGamepad isKindOfClass:[GCXboxGamepad class]]) {
        auto* xbox = static_cast<GCXboxGamepad*>(controller.extendedGamepad);
        info.has_elite_paddles = (xbox.paddleButton1 != nil || xbox.paddleButton2 != nil ||
                                  xbox.paddleButton3 != nil || xbox.paddleButton4 != nil);
      }
      info.has_adaptive_triggers =
          [controller.extendedGamepad isKindOfClass:[GCDualSenseGamepad class]];

      if (controller.haptics != nil) {
        NSSet<GCHapticsLocality>* localities = controller.haptics.supportedLocalities;
        info.has_haptics = true;
        info.has_dual_handle_haptics = [localities containsObject:GCHapticsLocalityLeftHandle] &&
                                       [localities containsObject:GCHapticsLocalityRightHandle];
        info.has_impulse_triggers = [localities containsObject:GCHapticsLocalityLeftTrigger] &&
                                    [localities containsObject:GCHapticsLocalityRightTrigger];
      }

      if (controller.battery != nil) {
        info.battery_level = controller.battery.batteryLevel;
        info.battery_state = GCInputDriver::MapRawBatteryState(
            static_cast<std::int64_t>(controller.battery.batteryState));
      }

      slot_meta.info = info;
      slot_meta.haptics = std::make_shared<ControllerHapticsBundle>();
      haptics_bundle = slot_meta.haptics;
      info_copy = info;
      conn_cb = connection_callback;
      handler_q = handler_queue;
      haptics_q = haptics_queue;
      enable_haptics = config.enable_haptics;
      enable_guide_capture = config.enable_guide_button_capture;
    }

    const auto slot_idx = static_cast<std::uint32_t>(assigned_slot);

    if (handler_q != nil) {
      controller.handlerQueue = handler_q;
    }
    if (!controller.isSnapshot) {
      controller.playerIndex = static_cast<GCControllerPlayerIndex>(slot_idx);
    }

    // macOS 27 Guide / Home button capture: disable system gesture interception on Home button.
    GCControllerButtonInput* home_btn = ResolveHomeButton(controller);
    if (enable_guide_capture && home_btn != nil) {
      home_btn.preferredSystemGestureState = GCSystemGestureStateDisabled;
    }

    std::weak_ptr<Impl> weak_impl = weak_from_this();
    __weak GCController* weak_controller = controller;

    controller.extendedGamepad.valueChangedHandler =
        ^(GCExtendedGamepad* /*gamepad*/, GCControllerElement* /*element*/) {
          @autoreleasepool {
            GCController* strong_ctrl = weak_controller;
            if (auto self = weak_impl.lock(); strong_ctrl != nil && self != nullptr) {
              self->PublishControllerState(slot_idx, strong_ctrl);
            }
          }
        };

    if (home_btn != nil) {
      home_btn.pressedChangedHandler =
          ^(GCControllerButtonInput* /*button*/, float /*value*/, BOOL pressed) {
            @autoreleasepool {
              GCController* strong_ctrl = weak_controller;
              if (auto self = weak_impl.lock(); strong_ctrl != nil && self != nullptr) {
                self->PublishControllerState(slot_idx, strong_ctrl);
                self->HandleGuideButtonEdge(slot_idx, pressed == YES, strong_ctrl);
              }
            }
          };
    }

    // Initialize CoreHaptics dual-motor engines on the haptics queue (gracefully skipped if
    // absent). Never hold the global `Impl::mutex` during CoreHaptics IPC; lock per-slot bundle.
    if (enable_haptics && controller.haptics != nil && haptics_q != nil &&
        haptics_bundle != nullptr) {
      std::weak_ptr<ControllerHapticsBundle> weak_bundle = haptics_bundle;
      dispatch_async(haptics_q, ^{
        @autoreleasepool {
          auto self = weak_impl.lock();
          if (self == nullptr || !self->alive.load(std::memory_order_acquire)) {
            return;
          }
          auto strong_bundle = weak_bundle.lock();
          if (strong_bundle == nullptr) {
            return;
          }
          {
            std::scoped_lock lock(self->mutex);
            const auto& slot_meta = self->meta[slot_idx];
            if (slot_meta.controller != controller || slot_meta.haptics != strong_bundle) {
              return;
            }
          }
          {
            std::scoped_lock haptics_lock(strong_bundle->mutex);
            if (!strong_bundle->torn_down) {
              strong_bundle->SetupLocked(controller, true);
            }
          }
          // Apply any coalesced rumble that raced in while async engine setup was running.
          strong_bundle->DrainPendingUpdates();
        }
      });
    }

    // Publish initial snapshot immediately so synchronous GetState sees the controller right away.
    PublishControllerState(slot_idx, controller);

    XELLO_LOG_INFO(base::LogCategory::kHid,
                   "Attached GameController slot {}: '{}' (kind={}, haptics={}, dual_handle={})",
                   slot_idx, info_copy.vendor_name, ControllerKindName(info_copy.kind),
                   info_copy.has_haptics, info_copy.has_dual_handle_haptics);

    if (conn_cb && alive.load(std::memory_order_acquire)) {
      conn_cb(slot_idx, true, info_copy);
    }
    return assigned_slot;
  }

  bool DetachControllerBySlot(std::uint32_t slot_index) {
    if (slot_index >= max_input_users) {
      return false;
    }

    GCController* detached_controller = nil;
    ConnectedControllerInfo prev_info{};
    ControllerConnectionCallback conn_cb;
    std::shared_ptr<ControllerHapticsBundle> haptics_to_teardown;

    {
      std::scoped_lock lock(mutex);
      auto& slot_meta = meta[slot_index];
      if (slot_meta.controller == nil) {
        return false;
      }

      detached_controller = slot_meta.controller;
      prev_info = slot_meta.info;
      prev_info.connected = false;
      haptics_to_teardown = std::move(slot_meta.haptics);

      slot_meta.controller = nil;
      slot_meta.info = ConnectedControllerInfo{};
      slot_meta.info.user_index = slot_index;
      slot_meta.last_vibration = XInputVibration{};
      slot_meta.last_guide_pressed = false;
      slot_meta.keystroke_synth.Reset();
      conn_cb = connection_callback;
    }

    @autoreleasepool {
      if (detached_controller != nil) {
        detached_controller.extendedGamepad.valueChangedHandler = nil;
        if (GCControllerButtonInput* home_btn = ResolveHomeButton(detached_controller);
            home_btn != nil) {
          home_btn.pressedChangedHandler = nil;
        }
        if (!detached_controller.isSnapshot) {
          detached_controller.playerIndex = GCControllerPlayerIndexUnset;
        }
        detached_controller = nil;
      }

      if (haptics_to_teardown != nullptr) {
        haptics_to_teardown->Teardown();
        haptics_to_teardown.reset();
      }
    }

    const std::uint64_t disc_ts = xello::base::QueryHostUptimeNs();
    raw_atomic_slots[slot_index].PublishDisconnected(disc_ts);
    atomic_slots[slot_index].PublishDisconnected(disc_ts);

    XELLO_LOG_INFO(base::LogCategory::kHid, "Detached GameController slot {}: '{}'", slot_index,
                   prev_info.vendor_name);

    if (conn_cb && alive.load(std::memory_order_acquire)) {
      conn_cb(slot_index, false, prev_info);
    }
    return true;
  }

  void DetachController(GCController* controller) {
    if (controller == nil) {
      return;
    }
    std::uint32_t found_slot = max_input_users;
    {
      std::scoped_lock lock(mutex);
      for (std::uint32_t i = 0U; i < max_input_users; ++i) {
        if (meta[i].controller == controller) {
          found_slot = i;
          break;
        }
      }
    }
    if (found_slot < max_input_users) {
      (void)DetachControllerBySlot(found_slot);
    }
  }
};

GCInputDriver::GCInputDriver(GCDriverConfig config) : impl_(std::make_shared<Impl>(config)) {}

GCInputDriver::~GCInputDriver() {
  try {
    Shutdown();
  } catch (const std::exception& err) {
    (void)std::fputs("GCInputDriver::~GCInputDriver suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("GCInputDriver::~GCInputDriver suppressed unknown exception\n", stderr);
  }
}

GuideButtonAction GCInputDriver::MapRawInAppHomeAction(std::int64_t raw_action) noexcept {
  if (raw_action == static_cast<std::int64_t>(GCControllerHomeButtonSettingInAppActionDefault)) {
    return GuideButtonAction::kSystemDefault;
  }
  if (raw_action == static_cast<std::int64_t>(GCControllerHomeButtonSettingInAppActionDefer)) {
    return GuideButtonAction::kDeferToApp;
  }
  if (raw_action == static_cast<std::int64_t>(GCControllerHomeButtonSettingInAppActionDisabled)) {
    return GuideButtonAction::kDisabled;
  }
  return GuideButtonAction::kUnknown;
}

BatteryState GCInputDriver::MapRawBatteryState(std::int64_t raw_battery_state) noexcept {
  if (raw_battery_state == static_cast<std::int64_t>(GCDeviceBatteryStateDischarging)) {
    return BatteryState::kDischarging;
  }
  if (raw_battery_state == static_cast<std::int64_t>(GCDeviceBatteryStateCharging)) {
    return BatteryState::kCharging;
  }
  if (raw_battery_state == static_cast<std::int64_t>(GCDeviceBatteryStateFull)) {
    return BatteryState::kFull;
  }
  return BatteryState::kUnknown;
}

AdaptiveTriggerConfig GCInputDriver::SanitizeAdaptiveTriggerConfig(
    const AdaptiveTriggerConfig& config) noexcept {
  const auto clamp01 = [](float v) noexcept -> float {
    return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
  };
  AdaptiveTriggerConfig out{};
  out.mode = config.mode;
  out.start_position = clamp01(config.start_position);
  out.end_position =
      std::clamp(clamp01(config.end_position), std::min(out.start_position + 0.01f, 1.0f), 1.0f);
  out.start_strength = clamp01(config.start_strength);
  out.end_strength = clamp01(config.end_strength);
  out.frequency = clamp01(config.frequency);
  return out;
}

ControllerKind GCInputDriver::ClassifyControllerMetadata(bool is_xbox_profile,
                                                         bool is_dualsense_profile,
                                                         bool is_dualshock_profile,
                                                         bool has_extended_gamepad,
                                                         std::string_view product_category,
                                                         std::string_view vendor_name) noexcept {
  if (is_xbox_profile || ContainsAsciiCaseInsensitive(product_category, "Xbox")) {
    return ControllerKind::kXbox;
  }
  if (is_dualsense_profile || ContainsAsciiCaseInsensitive(product_category, "DualSense")) {
    return ControllerKind::kDualSense;
  }
  if (is_dualshock_profile || ContainsAsciiCaseInsensitive(product_category, "DualShock")) {
    return ControllerKind::kDualShock4;
  }
  if (ContainsAsciiCaseInsensitive(product_category, "Switch") ||
      ContainsAsciiCaseInsensitive(product_category, "Nintendo") ||
      ContainsAsciiCaseInsensitive(vendor_name, "Switch") ||
      ContainsAsciiCaseInsensitive(vendor_name, "Nintendo") ||
      ContainsAsciiCaseInsensitive(vendor_name, "Pro Controller")) {
    return ControllerKind::kSwitchPro;
  }
  if (ContainsAsciiCaseInsensitive(product_category, "MFi") || has_extended_gamepad) {
    return ControllerKind::kMFi;
  }
  return ControllerKind::kUnknown;
}

bool GCInputDriver::ValidateCoreHapticsPatternForTesting(float base_sharpness,
                                                         float dynamic_intensity,
                                                         float dynamic_sharpness) {
  @autoreleasepool {
    NSError* err = nil;
    CHHapticPattern* pattern = CreateContinuousRumblePattern(base_sharpness, &err);
    if (pattern == nil || err != nil) {
      return false;
    }
    NSArray<CHHapticDynamicParameter*>* params =
        CreateRumbleDynamicParameters(dynamic_intensity, dynamic_sharpness, base_sharpness);
    // Also exercise nil-engine defensive safety on CoreHapticsEngineAdapter & HapticMotorChannel.
    CoreHapticsEngineAdapter nil_adapter(nil);
    nil_adapter.SetHandlers([](bool) {}, []() {});
    const bool nil_safe =
        !nil_adapter.HasPlayer() && !nil_adapter.RebuildContinuousPlayer(base_sharpness) &&
        !nil_adapter.StartEngine() && !nil_adapter.StartPlayer() &&
        !nil_adapter.SendDynamicParameters(dynamic_intensity, dynamic_sharpness, base_sharpness);
    nil_adapter.StopAndClear();
    HapticMotorChannel empty_channel;
    const bool empty_safe = !empty_channel.Setup(nil, nil, base_sharpness) &&
                            !empty_channel.SetupWithAdapter(nullptr, base_sharpness);
    empty_channel.ApplyIntensity(dynamic_intensity, dynamic_sharpness);
    ControllerHapticsBundle empty_bundle;
    empty_bundle.Setup(nil, false);
    empty_bundle.ApplyRumble(HapticRumbleCommand{});
    return params.count == 2U && nil_safe && empty_safe;
  }
}

bool GCInputDriver::Initialize() {
  if (impl_->initialized.exchange(true, std::memory_order_acq_rel)) {
    return true;
  }

  EnsureHidCVarsRegistered();
  impl_->alive.store(true, std::memory_order_release);

  @autoreleasepool {
    GCDriverConfig cfg_copy{};
    {
      std::scoped_lock lock(impl_->mutex);
      cfg_copy = impl_->config;
    }

    GCController.shouldMonitorBackgroundEvents = cfg_copy.monitor_background_events ? YES : NO;

    dispatch_queue_attr_t serial_work_item_attr =
        dispatch_queue_attr_make_with_autorelease_frequency(
            DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
    dispatch_queue_attr_t input_attr = dispatch_queue_attr_make_with_qos_class(
        serial_work_item_attr, QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_queue_t handler_q = dispatch_queue_create("com.xello.hid.gamecontroller", input_attr);
    dispatch_queue_set_specific(handler_q, &k_handler_queue_specific_key, impl_.get(), nullptr);

    dispatch_queue_attr_t haptics_attr =
        dispatch_queue_attr_make_with_qos_class(serial_work_item_attr, QOS_CLASS_USER_INITIATED, 0);
    dispatch_queue_t haptics_q = dispatch_queue_create("com.xello.hid.haptics", haptics_attr);
    dispatch_queue_set_specific(haptics_q, &k_haptics_queue_specific_key, impl_.get(), nullptr);

    NSOperationQueue* notif_q = [[NSOperationQueue alloc] init];
    notif_q.maxConcurrentOperationCount = 1;
    notif_q.name = @"com.xello.hid.gamecontroller.notifications";

    std::weak_ptr<Impl> weak_impl = impl_;

    // Initialize macOS 27 GCControllerHomeButtonSettingsManager.
    GCControllerHomeButtonSettingsManager* home_mgr =
        [[GCControllerHomeButtonSettingsManager alloc] initWithQueue:handler_q];
    if (home_mgr != nil) {
      home_mgr.settingsDidChangeHandler = ^(GCControllerHomeButtonSettingsManager* manager) {
        @autoreleasepool {
          auto self = weak_impl.lock();
          if (self == nullptr || !self->alive.load(std::memory_order_acquire)) {
            return;
          }
          NSError* err = nil;
          const GCControllerHomeButtonSettingInAppAction raw =
              [manager readControllerHomeButtonInAppActionWithError:&err];
          const GuideButtonAction mapped = MapRawInAppHomeAction(static_cast<std::int64_t>(raw));
          GuideSettingsChangedCallback cb;
          {
            std::scoped_lock lock(self->mutex);
            cb = self->guide_settings_callback;
          }
          if (cb) {
            cb(mapped);
          }
        }
      };
    }

    bool early_aborted = false;
    {
      std::scoped_lock lock(impl_->mutex);
      if (!impl_->alive.load(std::memory_order_acquire)) {
        early_aborted = true;
      } else {
        impl_->handler_queue = handler_q;
        impl_->haptics_queue = haptics_q;
        impl_->notification_queue = notif_q;
        impl_->home_settings_manager = home_mgr;
      }
    }
    if (early_aborted) {
      if (home_mgr != nil) {
        home_mgr.settingsDidChangeHandler = nil;
      }
      return false;
    }

    // Subscribe to connect / disconnect notifications on the dedicated serial NSOperationQueue,
    // capturing std::weak_ptr<Impl> directly (zero raw Impl* captures).
    id conn_obs = [NSNotificationCenter.defaultCenter
        addObserverForName:GCControllerDidConnectNotification
                    object:nil
                     queue:notif_q
                usingBlock:^(NSNotification* note) {
                  @autoreleasepool {
                    auto self = weak_impl.lock();
                    if (self == nullptr || !self->alive.load(std::memory_order_acquire)) {
                      return;
                    }
                    if ([note.object isKindOfClass:[GCController class]]) {
                      auto* controller = static_cast<GCController*>(note.object);
                      (void)self->AttachController(controller);
                    }
                  }
                }];

    id disc_obs = [NSNotificationCenter.defaultCenter
        addObserverForName:GCControllerDidDisconnectNotification
                    object:nil
                     queue:notif_q
                usingBlock:^(NSNotification* note) {
                  @autoreleasepool {
                    auto self = weak_impl.lock();
                    if (self == nullptr || !self->alive.load(std::memory_order_acquire)) {
                      return;
                    }
                    if ([note.object isKindOfClass:[GCController class]]) {
                      auto* controller = static_cast<GCController*>(note.object);
                      self->DetachController(controller);
                    }
                  }
                }];

    bool aborted = false;
    {
      std::scoped_lock lock(impl_->mutex);
      if (!impl_->alive.load(std::memory_order_acquire)) {
        aborted = true;
      } else {
        impl_->connect_observer = conn_obs;
        impl_->disconnect_observer = disc_obs;
      }
    }
    if (aborted) {
      if (conn_obs != nil) {
        [NSNotificationCenter.defaultCenter removeObserver:conn_obs];
      }
      if (disc_obs != nil) {
        [NSNotificationCenter.defaultCenter removeObserver:disc_obs];
      }
      if (notif_q != nil && [NSOperationQueue currentQueue] != notif_q) {
        [notif_q waitUntilAllOperationsAreFinished];
      }
      return false;
    }

    // Enumerate any already-paired controllers immediately.
    NSArray<GCController*>* existing = [GCController controllers];
    for (GCController* controller in existing) {
      if (!impl_->alive.load(std::memory_order_acquire)) {
        break;
      }
      (void)impl_->AttachController(controller);
    }
  }

  XELLO_LOG_INFO(base::LogCategory::kHid,
                 "GCInputDriver initialized (connected_controllers={}, guide_setting={})",
                 ConnectedCount(), GuideButtonActionName(QueryGuideButtonSetting()));
  return true;
}

void GCInputDriver::Shutdown() {
  if (!impl_->initialized.exchange(false, std::memory_order_acq_rel)) {
    return;
  }

  impl_->alive.store(false, std::memory_order_release);

  @autoreleasepool {
    id conn_obs = nil;
    id disc_obs = nil;
    NSOperationQueue* notif_q = nil;
    GCControllerHomeButtonSettingsManager* home_mgr = nil;
    dispatch_queue_t handler_q = nil;
    dispatch_queue_t haptics_q = nil;

    {
      std::scoped_lock lock(impl_->mutex);
      conn_obs = impl_->connect_observer;
      impl_->connect_observer = nil;
      disc_obs = impl_->disconnect_observer;
      impl_->disconnect_observer = nil;
      notif_q = impl_->notification_queue;
      impl_->notification_queue = nil;
      home_mgr = impl_->home_settings_manager;
      impl_->home_settings_manager = nil;
      handler_q = impl_->handler_queue;
      impl_->handler_queue = nil;
      haptics_q = impl_->haptics_queue;
      impl_->haptics_queue = nil;
    }

    if (conn_obs != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:conn_obs];
    }
    if (disc_obs != nil) {
      [NSNotificationCenter.defaultCenter removeObserver:disc_obs];
    }
    if (home_mgr != nil) {
      home_mgr.settingsDidChangeHandler = nil;
    }

    // Drain any in-flight notification operations before detaching slots so no attach races past
    // teardown (skip wait if Shutdown() was invoked from inside a notification callback).
    if (notif_q != nil && [NSOperationQueue currentQueue] != notif_q) {
      [notif_q waitUntilAllOperationsAreFinished];
    }

    for (std::uint32_t i = 0U; i < max_input_users; ++i) {
      (void)impl_->DetachControllerBySlot(i);
      impl_->atomic_slots[i].Reset();
      impl_->raw_atomic_slots[i].Reset();
    }

    // Drain any in-flight blocks on handler and haptics queues before releasing them, skipping
    // dispatch_sync if Shutdown() is already executing on that queue (prevents self-deadlock).
    if (handler_q != nil && dispatch_get_specific(&k_handler_queue_specific_key) != impl_.get()) {
      dispatch_sync(handler_q, ^{
                    });
    }
    if (haptics_q != nil && dispatch_get_specific(&k_haptics_queue_specific_key) != impl_.get()) {
      dispatch_sync(haptics_q, ^{
                    });
    }
  }
}

bool GCInputDriver::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

InputResult GCInputDriver::GetState(std::uint32_t user_index, XInputState* out_state,
                                    std::uint64_t* out_sample_timestamp_ns) const noexcept {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  // Zero locks, zero Objective-C message sends: pure lock-free atomic snapshot read.
  const GamepadSlotSnapshot snap = impl_->atomic_slots[user_index].ReadSnapshot();
  if (!snap.connected) {
    return InputResult::kDeviceNotConnected;
  }
  *out_state = snap.state;
  if (out_sample_timestamp_ns != nullptr) {
    *out_sample_timestamp_ns = snap.timestamp_ns;
  }
  return InputResult::kSuccess;
}

InputResult GCInputDriver::GetRawState(std::uint32_t user_index, XInputState* out_state,
                                       std::uint64_t* out_sample_timestamp_ns) const noexcept {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  const GamepadSlotSnapshot snap = impl_->raw_atomic_slots[user_index].ReadSnapshot();
  if (!snap.connected) {
    return InputResult::kDeviceNotConnected;
  }
  *out_state = snap.state;
  if (out_sample_timestamp_ns != nullptr) {
    *out_sample_timestamp_ns = snap.timestamp_ns;
  }
  return InputResult::kSuccess;
}

bool GCInputDriver::IsControllerConnected(std::uint32_t user_index) const noexcept {
  if (user_index >= max_input_users) {
    return false;
  }
  return impl_->atomic_slots[user_index].IsConnected();
}

std::uint32_t GCInputDriver::ConnectedCount() const noexcept {
  std::uint32_t count = 0U;
  for (std::uint32_t i = 0U; i < max_input_users; ++i) {
    if (impl_->atomic_slots[i].IsConnected()) {
      ++count;
    }
  }
  return count;
}

ConnectedControllerInfo GCInputDriver::GetControllerInfo(std::uint32_t user_index) const {
  ConnectedControllerInfo empty{};
  empty.user_index = user_index;
  if (user_index >= max_input_users) {
    return empty;
  }
  ConnectedControllerInfo info{};
  GCController* controller = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    info = impl_->meta[user_index].info;
    controller = impl_->meta[user_index].controller;
  }
  if (controller != nil) {
    @autoreleasepool {
      if (controller.battery != nil) {
        info.battery_level = controller.battery.batteryLevel;
        info.battery_state = GCInputDriver::MapRawBatteryState(
            static_cast<std::int64_t>(controller.battery.batteryState));
      }
      controller = nil;
    }
  }
  return info;
}

std::array<ConnectedControllerInfo, max_input_users> GCInputDriver::GetAllControllerInfo() const {
  std::array<ConnectedControllerInfo, max_input_users> all{};
  for (std::uint32_t i = 0U; i < max_input_users; ++i) {
    all[i] = GetControllerInfo(i);
  }
  return all;
}

InputResult GCInputDriver::SetVibration(std::uint32_t user_index,
                                        const XInputVibration& vibration) {
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  RumbleMappingConfig rumble_cfg{};
  bool has_haptics = false;
  dispatch_queue_t haptics_q = nil;
  std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
  {
    std::scoped_lock lock(impl_->mutex);
    auto& slot_meta = impl_->meta[user_index];
    if (slot_meta.controller == nil) {
      return InputResult::kDeviceNotConnected;
    }
    slot_meta.last_vibration = vibration;
    rumble_cfg = impl_->config.rumble;
    rumble_cfg.enabled =
        rumble_cfg.enabled && impl_->rumble_enabled.load(std::memory_order_acquire);
    has_haptics = slot_meta.info.has_haptics;
    haptics_q = impl_->haptics_queue;
    haptics_bundle = slot_meta.haptics;
  }

  if (!has_haptics || haptics_q == nil || haptics_bundle == nullptr) {
    return InputResult::kSuccess;
  }

  const HapticRumbleCommand cmd = MapXInputVibrationToHaptics(vibration, rumble_cfg);
  if (!haptics_bundle->EnqueueRumbleUpdate(cmd)) {
    // Already coalesced into an in-flight drain block on haptics_queue.
    return InputResult::kSuccess;
  }
  std::weak_ptr<Impl> weak_impl = impl_;
  std::weak_ptr<ControllerHapticsBundle> weak_bundle = haptics_bundle;
  dispatch_async(haptics_q, ^{
    @autoreleasepool {
      auto self = weak_impl.lock();
      if (self == nullptr || !self->alive.load(std::memory_order_acquire)) {
        return;
      }
      auto strong_bundle = weak_bundle.lock();
      if (strong_bundle == nullptr) {
        return;
      }
      strong_bundle->DrainPendingUpdates();
    }
  });
  return InputResult::kSuccess;
}

InputResult GCInputDriver::SetImpulseTriggerVibration(std::uint32_t user_index,
                                                      float left_intensity, float right_intensity) {
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  bool connected = false;
  bool has_triggers = false;
  dispatch_queue_t haptics_q = nil;
  std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
  {
    std::scoped_lock lock(impl_->mutex);
    auto& slot_meta = impl_->meta[user_index];
    connected = (slot_meta.controller != nil);
    has_triggers = slot_meta.info.has_impulse_triggers;
    haptics_q = impl_->haptics_queue;
    haptics_bundle = slot_meta.haptics;
  }
  if (!connected) {
    return InputResult::kDeviceNotConnected;
  }
  if (!has_triggers) {
    return InputResult::kNotSupported;
  }
  if (!impl_->rumble_enabled.load(std::memory_order_acquire) || haptics_q == nil ||
      haptics_bundle == nullptr) {
    return InputResult::kSuccess;
  }

  const float left_clamped =
      std::isfinite(left_intensity) ? std::clamp(left_intensity, 0.0f, 1.0f) : 0.0f;
  const float right_clamped =
      std::isfinite(right_intensity) ? std::clamp(right_intensity, 0.0f, 1.0f) : 0.0f;

  if (!haptics_bundle->EnqueueImpulseTriggerUpdate(left_clamped, right_clamped)) {
    return InputResult::kSuccess;
  }
  std::weak_ptr<Impl> weak_impl = impl_;
  std::weak_ptr<ControllerHapticsBundle> weak_bundle = haptics_bundle;
  dispatch_async(haptics_q, ^{
    @autoreleasepool {
      auto self = weak_impl.lock();
      if (self == nullptr || !self->alive.load(std::memory_order_acquire)) {
        return;
      }
      auto strong_bundle = weak_bundle.lock();
      if (strong_bundle == nullptr) {
        return;
      }
      strong_bundle->DrainPendingUpdates();
    }
  });
  return InputResult::kSuccess;
}

InputResult GCInputDriver::SetDualSenseAdaptiveTrigger(std::uint32_t user_index, bool right_trigger,
                                                       const AdaptiveTriggerConfig& config) {
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  GCController* controller = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    controller = impl_->meta[user_index].controller;
  }
  if (controller == nil) {
    return InputResult::kDeviceNotConnected;
  }
  if (![controller.extendedGamepad isKindOfClass:[GCDualSenseGamepad class]]) {
    return InputResult::kNotSupported;
  }

  @autoreleasepool {
    auto* dualsense = static_cast<GCDualSenseGamepad*>(controller.extendedGamepad);
    GCDualSenseAdaptiveTrigger* trigger =
        right_trigger ? dualsense.rightTrigger : dualsense.leftTrigger;
    if (trigger == nil) {
      return InputResult::kNotSupported;
    }

    const AdaptiveTriggerConfig s = SanitizeAdaptiveTriggerConfig(config);
    switch (s.mode) {
      case AdaptiveTriggerMode::kOff:
        [trigger setModeOff];
        break;
      case AdaptiveTriggerMode::kFeedback:
        [trigger setModeFeedbackWithStartPosition:s.start_position
                                resistiveStrength:s.start_strength];
        break;
      case AdaptiveTriggerMode::kWeapon:
        [trigger setModeWeaponWithStartPosition:s.start_position
                                    endPosition:s.end_position
                              resistiveStrength:s.start_strength];
        break;
      case AdaptiveTriggerMode::kVibration:
        [trigger setModeVibrationWithStartPosition:s.start_position
                                         amplitude:s.start_strength
                                         frequency:s.frequency];
        break;
      case AdaptiveTriggerMode::kSlopeFeedback:
        [trigger setModeSlopeFeedbackWithStartPosition:s.start_position
                                           endPosition:s.end_position
                                         startStrength:s.start_strength
                                           endStrength:s.end_strength];
        break;
    }
  }
  return InputResult::kSuccess;
}

XInputVibration GCInputDriver::GetLastVibration(std::uint32_t user_index) const noexcept {
  if (user_index >= max_input_users) {
    return XInputVibration{};
  }
  std::scoped_lock lock(impl_->mutex);
  return impl_->meta[user_index].last_vibration;
}

void GCInputDriver::SetRumbleEnabled(bool enabled) noexcept {
  impl_->rumble_enabled.store(enabled, std::memory_order_release);
  if (!enabled) {
    for (std::uint32_t i = 0U; i < max_input_users; ++i) {
      if (IsControllerConnected(i)) {
        (void)SetVibration(i, XInputVibration{});
      }
    }
  }
}

bool GCInputDriver::IsRumbleEnabled() const noexcept {
  return impl_->rumble_enabled.load(std::memory_order_acquire);
}

InputResult GCInputDriver::GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                                           XInputCapabilities* out_caps) const {
  if (out_caps == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (flags != 0U && (flags & xinput_flag_gamepad) == 0U) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  bool connected = false;
  bool has_haptics = false;
  {
    std::scoped_lock lock(impl_->mutex);
    const auto& slot_meta = impl_->meta[user_index];
    connected = (slot_meta.controller != nil);
    has_haptics = slot_meta.info.has_haptics;
  }
  if (!connected) {
    return InputResult::kDeviceNotConnected;
  }

  XInputCapabilities caps{};
  caps.type = xinput_devtype_gamepad;
  caps.sub_type = xinput_devsubtype_gamepad;
  caps.flags = has_haptics ? xinput_caps_ffb_supported : 0U;
  caps.gamepad.buttons = xinput_button_standard_mask;
  caps.gamepad.left_trigger = 0xFFU;
  caps.gamepad.right_trigger = 0xFFU;
  caps.gamepad.thumb_lx = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_ly = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_rx = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_ry = static_cast<std::int16_t>(0xFFC0);
  caps.vibration.left_motor_speed = has_haptics ? 0xFF00U : 0U;
  caps.vibration.right_motor_speed = has_haptics ? 0xFF00U : 0U;
  *out_caps = caps;
  return InputResult::kSuccess;
}

bool GCInputDriver::PollRepeatKeystroke(std::uint32_t user_index, std::uint64_t now_ns,
                                        XInputKeystroke* out_keystroke) {
  if (out_keystroke == nullptr) {
    return false;
  }
  std::scoped_lock lock(impl_->mutex);
  if (user_index == user_index_any) {
    for (std::uint32_t i = 0U; i < max_input_users; ++i) {
      if (impl_->meta[i].controller != nil &&
          impl_->meta[i].keystroke_synth.PollRepeat(static_cast<std::uint8_t>(i), now_ns,
                                                    out_keystroke)) {
        return true;
      }
    }
    return false;
  }
  if (user_index >= max_input_users || impl_->meta[user_index].controller == nil) {
    return false;
  }
  return impl_->meta[user_index].keystroke_synth.PollRepeat(static_cast<std::uint8_t>(user_index),
                                                            now_ns, out_keystroke);
}

GuideButtonAction GCInputDriver::QueryGuideButtonSetting() const {
  @autoreleasepool {
    GCControllerHomeButtonSettingsManager* mgr = nil;
    {
      std::scoped_lock lock(impl_->mutex);
      mgr = impl_->home_settings_manager;
    }
    if (mgr == nil) {
      mgr = [[GCControllerHomeButtonSettingsManager alloc] init];
    }
    if (mgr == nil) {
      return GuideButtonAction::kUnknown;
    }
    NSError* error = nil;
    const GCControllerHomeButtonSettingInAppAction raw =
        [mgr readControllerHomeButtonInAppActionWithError:&error];
    return MapRawInAppHomeAction(static_cast<std::int64_t>(raw));
  }
}

GuideButtonSettingsResult GCInputDriver::QueryGuideButtonSettingDetailed() const {
  GuideButtonSettingsResult result{};
  @autoreleasepool {
    GCControllerHomeButtonSettingsManager* mgr = nil;
    {
      std::scoped_lock lock(impl_->mutex);
      mgr = impl_->home_settings_manager;
    }
    if (mgr == nil) {
      mgr = [[GCControllerHomeButtonSettingsManager alloc] init];
    }
    if (mgr == nil) {
      result.error_message = "GCControllerHomeButtonSettingsManager unavailable";
      return result;
    }

    GCControllerHomeButtonSettingCustomizationStatus customization =
        GCControllerHomeButtonSettingCustomizationDefault;
    NSError* error = nil;
    const GCControllerHomeButtonSettingInAppAction raw =
        [mgr readControllerHomeButtonInAppAction:&customization withError:&error];
    result.action = MapRawInAppHomeAction(static_cast<std::int64_t>(raw));
    result.user_customized = (customization == GCControllerHomeButtonSettingCustomizationUser);
    if (error != nil) {
      result.error_message = ToStdString(error.localizedDescription);
    }
  }
  return result;
}

bool GCInputDriver::OpenGuideButtonSettings(std::string* out_error) const {
  if (ConnectedCount() == 0U) {
    if (out_error != nullptr) {
      *out_error = "No game controller connected";
    }
    return false;
  }
  @autoreleasepool {
    GCControllerHomeButtonSettingsManager* mgr = nil;
    {
      std::scoped_lock lock(impl_->mutex);
      mgr = impl_->home_settings_manager;
    }
    if (mgr == nil) {
      mgr = [[GCControllerHomeButtonSettingsManager alloc] init];
    }
    if (mgr == nil) {
      if (out_error != nullptr) {
        *out_error = "GCControllerHomeButtonSettingsManager unavailable";
      }
      return false;
    }

    const char* suppress_ui = std::getenv("XELLO_SUPPRESS_SYSTEM_SETTINGS_UI");
    const char* xctest_cfg = std::getenv("XCTestConfigurationFilePath");
    if ((suppress_ui != nullptr && suppress_ui[0] != '\0' && suppress_ui[0] != '0') ||
        (xctest_cfg != nullptr && xctest_cfg[0] != '\0')) {
      if (out_error != nullptr) {
        *out_error = "System Settings UI suppressed in automated test mode";
      }
      return false;
    }

    NSError* error = nil;
    const BOOL opened = [mgr openControllerHomeButtonSettingsForActivity:
                                 GCControllerHomeButtonSettingsCustomizeInAppActionActivity
                                                                   error:&error];
    if (!opened && out_error != nullptr) {
      *out_error = error != nil ? ToStdString(error.localizedDescription)
                                : "Failed to open controller Home button settings";
    }
    return opened == YES;
  }
}

void GCInputDriver::SetGuideButtonCallback(GuideButtonCallback callback) {
  std::scoped_lock lock(impl_->mutex);
  impl_->guide_callback = std::move(callback);
}

void GCInputDriver::SetGuideSettingsChangedCallback(GuideSettingsChangedCallback callback) {
  std::scoped_lock lock(impl_->mutex);
  impl_->guide_settings_callback = std::move(callback);
}

void GCInputDriver::SetConnectionCallback(ControllerConnectionCallback callback) {
  std::scoped_lock lock(impl_->mutex);
  impl_->connection_callback = std::move(callback);
}

void GCInputDriver::SetKeystrokeCallback(GamepadKeystrokeCallback callback) {
  std::scoped_lock lock(impl_->mutex);
  impl_->keystroke_callback = std::move(callback);
}

void GCInputDriver::SetMappingConfig(const GamepadMappingConfig& config) {
  std::scoped_lock lock(impl_->mutex);
  impl_->config.mapping = config;
}

GamepadMappingConfig GCInputDriver::GetMappingConfig() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->config.mapping;
}

void GCInputDriver::SetRumbleConfig(const RumbleMappingConfig& config) {
  std::scoped_lock lock(impl_->mutex);
  impl_->config.rumble = config;
}

RumbleMappingConfig GCInputDriver::GetRumbleConfig() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->config.rumble;
}

void GCInputDriver::SetKeystrokeRepeatConfig(const KeystrokeRepeatConfig& config) {
  std::scoped_lock lock(impl_->mutex);
  impl_->repeat_config = config;
  for (auto& slot_meta : impl_->meta) {
    slot_meta.keystroke_synth.SetRepeatConfig(config);
  }
}

KeystrokeRepeatConfig GCInputDriver::GetKeystrokeRepeatConfig() const {
  std::scoped_lock lock(impl_->mutex);
  return impl_->repeat_config;
}

std::int32_t GCInputDriver::AttachSyntheticSnapshotControllerForTesting() {
  @autoreleasepool {
    GCController* snapshot = [GCController controllerWithExtendedGamepad];
    if (snapshot == nil) {
      return -1;
    }
    return impl_->AttachController(snapshot);
  }
}

bool GCInputDriver::UpdateSyntheticSnapshotForTesting(std::uint32_t user_index,
                                                      const RawGamepadSample& sample) {
  if (user_index >= max_input_users) {
    return false;
  }

  GCController* controller = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    controller = impl_->meta[user_index].controller;
    if (controller == nil || !controller.isSnapshot) {
      return false;
    }
    if (sample.kind != ControllerKind::kUnknown) {
      impl_->meta[user_index].info.kind = sample.kind;
    }
  }

  @autoreleasepool {
    GCExtendedGamepad* gp = controller.extendedGamepad;
    if (gp == nil) {
      return false;
    }

    const float dpad_x = ((sample.buttons & xinput_button_dpad_right) != 0U ? 1.0f : 0.0f) -
                         ((sample.buttons & xinput_button_dpad_left) != 0U ? 1.0f : 0.0f);
    const float dpad_y = ((sample.buttons & xinput_button_dpad_up) != 0U ? 1.0f : 0.0f) -
                         ((sample.buttons & xinput_button_dpad_down) != 0U ? 1.0f : 0.0f);
    [gp.dpad setValueForXAxis:dpad_x yAxis:dpad_y];

    [gp.buttonA setValue:((sample.buttons & xinput_button_a) != 0U) ? 1.0f : 0.0f];
    [gp.buttonB setValue:((sample.buttons & xinput_button_b) != 0U) ? 1.0f : 0.0f];
    [gp.buttonX setValue:((sample.buttons & xinput_button_x) != 0U) ? 1.0f : 0.0f];
    [gp.buttonY setValue:((sample.buttons & xinput_button_y) != 0U) ? 1.0f : 0.0f];
    [gp.leftShoulder setValue:((sample.buttons & xinput_button_left_shoulder) != 0U) ? 1.0f : 0.0f];
    [gp.rightShoulder
        setValue:((sample.buttons & xinput_button_right_shoulder) != 0U) ? 1.0f : 0.0f];
    [gp.buttonMenu setValue:((sample.buttons & xinput_button_start) != 0U) ? 1.0f : 0.0f];
    if (gp.buttonOptions != nil) {
      [gp.buttonOptions setValue:((sample.buttons & xinput_button_back) != 0U) ? 1.0f : 0.0f];
    }
    if (gp.leftThumbstickButton != nil) {
      [gp.leftThumbstickButton
          setValue:((sample.buttons & xinput_button_left_thumb) != 0U) ? 1.0f : 0.0f];
    }
    if (gp.rightThumbstickButton != nil) {
      [gp.rightThumbstickButton
          setValue:((sample.buttons & xinput_button_right_thumb) != 0U) ? 1.0f : 0.0f];
    }
    if (GCControllerButtonInput* home_btn = ResolveHomeButton(controller); home_btn != nil) {
      [home_btn setValue:sample.guide_pressed ? 1.0f : 0.0f];
    }

    [gp.leftThumbstick setValueForXAxis:sample.left_stick_x yAxis:sample.left_stick_y];
    [gp.rightThumbstick setValueForXAxis:sample.right_stick_x yAxis:sample.right_stick_y];
    [gp.leftTrigger setValue:sample.left_trigger];
    [gp.rightTrigger setValue:sample.right_trigger];

    dispatch_queue_t handler_q = nil;
    {
      std::scoped_lock lock(impl_->mutex);
      handler_q = impl_->handler_queue;
    }
    if (handler_q != nil && dispatch_get_specific(&k_handler_queue_specific_key) != impl_.get()) {
      dispatch_sync(handler_q, ^{
                    });
    }

    impl_->PublishControllerState(user_index, controller);
  }
  return true;
}

bool GCInputDriver::DetachSyntheticSnapshotControllerForTesting(std::uint32_t user_index) {
  return impl_->DetachControllerBySlot(user_index);
}

void GCInputDriver::TriggerGuideButtonForTesting(std::uint32_t user_index, bool pressed) {
  impl_->HandleGuideButtonEdge(user_index, pressed);
}

bool GCInputDriver::DispatchGuideButtonOnHandlerQueueForTesting(std::uint32_t user_index,
                                                                bool pressed) {
  dispatch_queue_t handler_q = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    handler_q = impl_->handler_queue;
  }
  if (handler_q == nil) {
    return false;
  }
  if (dispatch_get_specific(&k_handler_queue_specific_key) == impl_.get()) {
    impl_->HandleGuideButtonEdge(user_index, pressed);
    return true;
  }
  std::weak_ptr<Impl> weak_impl = impl_;
  dispatch_sync(handler_q, ^{
    if (auto self = weak_impl.lock(); self != nullptr) {
      self->HandleGuideButtonEdge(user_index, pressed);
    }
  });
  return true;
}

bool GCInputDriver::ExerciseNotificationLifecycleForTesting() {
  if (!IsInitialized()) {
    return false;
  }
  @autoreleasepool {
    GCController* snapshot = [GCController controllerWithExtendedGamepad];
    if (snapshot == nil) {
      return false;
    }

    NSOperationQueue* notif_q = nil;
    GCControllerHomeButtonSettingsManager* home_mgr = nil;
    dispatch_queue_t handler_q = nil;
    {
      std::scoped_lock lock(impl_->mutex);
      notif_q = impl_->notification_queue;
      home_mgr = impl_->home_settings_manager;
      handler_q = impl_->handler_queue;
    }

    // Exercise live NSNotificationCenter connect observer (including duplicate-connect guard).
    [NSNotificationCenter.defaultCenter postNotificationName:GCControllerDidConnectNotification
                                                      object:snapshot];
    [NSNotificationCenter.defaultCenter postNotificationName:GCControllerDidConnectNotification
                                                      object:snapshot];
    if (notif_q != nil && [NSOperationQueue currentQueue] != notif_q) {
      [notif_q waitUntilAllOperationsAreFinished];
    }

    // Exercise live valueChangedHandler, Home button pressedChangedHandler, and settings handler
    // serialized onto handler_queue so setValue:'s async dispatches never race the test callbacks.
    GCExtendedGamepad* gp = snapshot.extendedGamepad;
    GCControllerButtonInput* home_btn = ResolveHomeButton(snapshot);
    auto run_handlers = ^{
      if (gp.valueChangedHandler != nil) {
        gp.valueChangedHandler(gp, gp.buttonB);
      }
      if (home_btn != nil && home_btn.pressedChangedHandler != nil) {
        home_btn.pressedChangedHandler(home_btn, 1.0f, YES);
        home_btn.pressedChangedHandler(home_btn, 0.0f, NO);
      }
      if (home_mgr != nil && home_mgr.settingsDidChangeHandler != nil) {
        home_mgr.settingsDidChangeHandler(home_mgr);
      }
    };

    [gp.buttonB setValue:1.0f];
    if (home_btn != nil) {
      [home_btn setValue:1.0f];
      [home_btn setValue:0.0f];
    }
    if (handler_q != nil && dispatch_get_specific(&k_handler_queue_specific_key) != impl_.get()) {
      dispatch_sync(handler_q, run_handlers);
    } else {
      run_handlers();
    }

    // Exercise live NSNotificationCenter disconnect observer.
    [NSNotificationCenter.defaultCenter postNotificationName:GCControllerDidDisconnectNotification
                                                      object:snapshot];
    if (notif_q != nil && [NSOperationQueue currentQueue] != notif_q) {
      [notif_q waitUntilAllOperationsAreFinished];
    }
    if (handler_q != nil && dispatch_get_specific(&k_handler_queue_specific_key) != impl_.get()) {
      dispatch_sync(handler_q, ^{
                    });
    }
    return true;
  }
}

bool GCInputDriver::AttachSyntheticHapticsForTesting(std::uint32_t user_index, bool dual_handle,
                                                     bool impulse_triggers) {
  if (user_index >= max_input_users) {
    return false;
  }
  std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
  {
    std::scoped_lock lock(impl_->mutex);
    auto& slot_meta = impl_->meta[user_index];
    if (slot_meta.controller == nil || slot_meta.haptics == nullptr) {
      return false;
    }
    haptics_bundle = slot_meta.haptics;
  }
  {
    std::scoped_lock haptics_lock(haptics_bundle->mutex);
    if (haptics_bundle->torn_down) {
      return false;
    }
    haptics_bundle->SetupSyntheticLocked(dual_handle, impulse_triggers);
  }
  {
    std::scoped_lock lock(impl_->mutex);
    auto& slot_meta = impl_->meta[user_index];
    if (slot_meta.controller == nil || slot_meta.haptics != haptics_bundle) {
      return false;
    }
    slot_meta.info.has_haptics = true;
    slot_meta.info.has_dual_handle_haptics = dual_handle;
    slot_meta.info.has_impulse_triggers = impulse_triggers;
  }
  return true;
}

bool GCInputDriver::TriggerSyntheticHapticsResetForTesting(std::uint32_t user_index,
                                                           bool permanent_stop) {
  if (user_index >= max_input_users) {
    return false;
  }
  dispatch_queue_t haptics_q = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    haptics_q = impl_->haptics_queue;
  }
  if (haptics_q != nil && dispatch_get_specific(&k_haptics_queue_specific_key) != impl_.get()) {
    dispatch_sync(haptics_q, ^{
                  });
  }
  std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
  {
    std::scoped_lock lock(impl_->mutex);
    haptics_bundle = impl_->meta[user_index].haptics;
  }
  if (haptics_bundle == nullptr) {
    return false;
  }
  std::scoped_lock haptics_lock(haptics_bundle->mutex);
  if (haptics_bundle->torn_down) {
    return false;
  }
  if (auto* left =
          dynamic_cast<SyntheticHapticEngineAdapter*>(haptics_bundle->left_handle.adapter())) {
    left->SimulateReset(permanent_stop);
    return true;
  }
  return false;
}

bool GCInputDriver::FailNextSyntheticStartPlayerForTesting(std::uint32_t user_index) {
  if (user_index >= max_input_users) {
    return false;
  }
  std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
  {
    std::scoped_lock lock(impl_->mutex);
    haptics_bundle = impl_->meta[user_index].haptics;
  }
  if (haptics_bundle == nullptr) {
    return false;
  }
  std::scoped_lock haptics_lock(haptics_bundle->mutex);
  if (haptics_bundle->torn_down) {
    return false;
  }
  if (auto* left =
          dynamic_cast<SyntheticHapticEngineAdapter*>(haptics_bundle->left_handle.adapter())) {
    left->FailNextStartPlayer();
    return true;
  }
  return false;
}

GCInputDriver::SyntheticHapticsMetrics GCInputDriver::QuerySyntheticHapticsMetricsForTesting(
    std::uint32_t user_index) const {
  SyntheticHapticsMetrics out{};
  if (user_index >= max_input_users) {
    return out;
  }
  dispatch_queue_t haptics_q = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    haptics_q = impl_->haptics_queue;
  }
  if (haptics_q != nil && dispatch_get_specific(&k_haptics_queue_specific_key) != impl_.get()) {
    dispatch_sync(haptics_q, ^{
                  });
  }
  std::shared_ptr<ControllerHapticsBundle> haptics_bundle;
  {
    std::scoped_lock lock(impl_->mutex);
    haptics_bundle = impl_->meta[user_index].haptics;
  }
  if (haptics_bundle == nullptr) {
    return out;
  }
  std::scoped_lock haptics_lock(haptics_bundle->mutex);
  {
    std::scoped_lock plock(haptics_bundle->pending_mutex);
    out.coalesced_updates = haptics_bundle->coalesced_updates;
    out.scheduled_dispatches = haptics_bundle->scheduled_dispatches;
  }
  const auto accumulate = [&](const std::shared_ptr<SyntheticChannelLog>& log, float* out_last) {
    if (log == nullptr) {
      return;
    }
    std::scoped_lock l(log->mutex);
    out.engine_starts += log->engine_starts;
    out.player_starts += log->player_starts;
    out.player_rebuilds += log->player_rebuilds;
    out.dynamic_updates += log->dynamic_updates;
    *out_last = log->last_intensity;
  };
  accumulate(haptics_bundle->left_log, &out.last_left_intensity);
  accumulate(haptics_bundle->right_log, &out.last_right_intensity);
  accumulate(haptics_bundle->left_trigger_log, &out.last_left_trigger_intensity);
  accumulate(haptics_bundle->right_trigger_log, &out.last_right_trigger_intensity);
  return out;
}

}  // namespace xello::hid
