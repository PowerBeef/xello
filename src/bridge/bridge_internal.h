// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/bridge/xello_bridge.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/kernel_state.h"
#include "xello/runtime/emulator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace xello::bridge::detail {

inline constexpr std::size_t k_frame_ring_capacity = 120U;
inline constexpr std::uint32_t k_base_rt_width = 1280U;
inline constexpr std::uint32_t k_base_rt_height = 720U;
inline constexpr std::uint32_t k_min_resolution_scale = 1U;
inline constexpr std::uint32_t k_max_resolution_scale = 3U;
inline constexpr std::uint32_t k_max_stick_deadzone = 32766U;
inline constexpr std::uint32_t k_max_trigger_threshold = 255U;

// Layered per-setting bridge state ([P0-BRG-02]): keeps explicit global user preferences strictly
// separate from transient per-session runtime overrides so mid-game tweaks NEVER promote into
// kGlobalToml or override subsequent titles' profiles.
template <typename T>
struct LayeredSetting {
  std::optional<T> global_value;
  std::optional<T> runtime_override;

  void Set(T value, xello::base::CVarSource source) {
    if (source == xello::base::CVarSource::kRuntimeOverride) {
      runtime_override = std::move(value);
    } else {
      global_value = std::move(value);
    }
  }

  void ClearRuntimeOverride() noexcept { runtime_override.reset(); }

  [[nodiscard]] bool HasRuntimeOverride() const noexcept { return runtime_override.has_value(); }

  [[nodiscard]] T EffectiveOr(T fallback) const {
    if (runtime_override.has_value()) {
      return *runtime_override;
    }
    if (global_value.has_value()) {
      return *global_value;
    }
    return fallback;
  }
};

// Ref-counted callback hub so background lambdas (MacInputSystem guide button, session_thread)
// never hold raw XelloEngine* pointers and teardown deterministically drains all in-flight
// callbacks via an atomic counter + condition_variable barrier (CRIT-2).
struct CallbackHub {
  std::mutex mutex;
  std::condition_variable drain_cv;
  std::atomic<std::uint32_t> in_flight_guide{0U};
  std::atomic<std::uint32_t> in_flight_state{0U};
  std::thread::id active_guide_thread{};
  std::thread::id active_state_thread{};
  bool shutting_down = false;
  XelloGuideButtonCallback guide_callback = nullptr;
  void* guide_user_data = nullptr;
  XelloStateChangeCallback state_callback = nullptr;
  void* state_user_data = nullptr;

  void InvokeGuide(std::uint32_t user_index, bool pressed) {
    XelloGuideButtonCallback cb = nullptr;
    void* ud = nullptr;
    {
      std::scoped_lock lock(mutex);
      if (shutting_down || guide_callback == nullptr) {
        return;
      }
      cb = guide_callback;
      ud = guide_user_data;
      in_flight_guide.fetch_add(1U, std::memory_order_acq_rel);
      active_guide_thread = std::this_thread::get_id();
    }
    struct Guard {
      CallbackHub* hub;
      ~Guard() {
        std::scoped_lock lock(hub->mutex);
        if (hub->in_flight_guide.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
          hub->active_guide_thread = std::thread::id{};
          hub->drain_cv.notify_all();
        }
      }
    } guard{this};
    cb(user_index, pressed ? 1U : 0U, ud);
  }

  void InvokeState(XelloSessionState new_state) {
    XelloStateChangeCallback cb = nullptr;
    void* ud = nullptr;
    {
      std::scoped_lock lock(mutex);
      if (shutting_down || state_callback == nullptr) {
        return;
      }
      cb = state_callback;
      ud = state_user_data;
      in_flight_state.fetch_add(1U, std::memory_order_acq_rel);
      active_state_thread = std::this_thread::get_id();
    }
    struct Guard {
      CallbackHub* hub;
      ~Guard() {
        std::scoped_lock lock(hub->mutex);
        if (hub->in_flight_state.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
          hub->active_state_thread = std::thread::id{};
          hub->drain_cv.notify_all();
        }
      }
    } guard{this};
    cb(new_state, ud);
  }

  void WaitForGuideDrainLocked(std::unique_lock<std::mutex>& lock) {
    const std::thread::id self_tid = std::this_thread::get_id();
    drain_cv.wait(lock, [this, self_tid]() {
      const std::uint32_t active = in_flight_guide.load(std::memory_order_acquire);
      if (active == 0U) {
        return true;
      }
      return active == 1U && active_guide_thread == self_tid;
    });
  }

  void WaitForStateDrainLocked(std::unique_lock<std::mutex>& lock) {
    const std::thread::id self_tid = std::this_thread::get_id();
    drain_cv.wait(lock, [this, self_tid]() {
      const std::uint32_t active = in_flight_state.load(std::memory_order_acquire);
      if (active == 0U) {
        return true;
      }
      return active == 1U && active_state_thread == self_tid;
    });
  }

  void ShutdownAndDrain() {
    std::unique_lock lock(mutex);
    shutting_down = true;
    guide_callback = nullptr;
    guide_user_data = nullptr;
    state_callback = nullptr;
    state_user_data = nullptr;
    WaitForGuideDrainLocked(lock);
    WaitForStateDrainLocked(lock);
  }
};

// Ref-counted frame-timing ring hub so Metal4GraphicsSystem's FramePresentCallback never holds a
// raw XelloEngine* pointer.
struct FrameTimingHub {
  mutable std::mutex mutex;
  std::array<double, k_frame_ring_capacity> frame_times_ms{};
  std::size_t write_idx = 0U;
  std::size_t count = 0U;
  std::uint64_t last_observed_frames = 0U;
  std::uint64_t last_frame_time_ns = 0U;
  double last_fps = 0.0;
  double last_frame_time_ms = 0.0;

  void PushSampleLocked(double raw_ms) noexcept {
    const double clamped_ms = std::clamp(raw_ms, 0.05, 10000.0);
    frame_times_ms[write_idx] = clamped_ms;
    write_idx = (write_idx + 1U) % k_frame_ring_capacity;
    if (count < k_frame_ring_capacity) {
      ++count;
    }
    last_frame_time_ms = clamped_ms;

    const std::size_t window = std::min<std::size_t>(count, 16U);
    double sum_ms = 0.0;
    for (std::size_t i = 0U; i < window; ++i) {
      const std::size_t idx = (write_idx + k_frame_ring_capacity - 1U - i) % k_frame_ring_capacity;
      sum_ms += frame_times_ms[idx];
    }
    const double avg_ms = sum_ms / static_cast<double>(window);
    last_fps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;
  }

  void Sync(std::uint64_t current_frames, double fallback_interval_ms) noexcept {
    std::scoped_lock lock(mutex);
    if (current_frames > last_observed_frames) {
      const std::uint64_t now_ns = xello::base::QueryHostUptimeNs();
      const std::uint64_t delta_frames = current_frames - last_observed_frames;
      double per_frame_ms = 16.6667;
      if (last_frame_time_ns != 0U && now_ns > last_frame_time_ns) {
        const double elapsed_ms = static_cast<double>(now_ns - last_frame_time_ns) / 1'000'000.0;
        per_frame_ms = elapsed_ms / static_cast<double>(delta_frames);
      } else if (fallback_interval_ms > 0.0) {
        per_frame_ms = fallback_interval_ms;
      }
      const std::size_t samples =
          static_cast<std::size_t>(std::min<std::uint64_t>(delta_frames, 8U));
      for (std::size_t i = 0U; i < samples; ++i) {
        PushSampleLocked(per_frame_ms);
      }
      last_observed_frames = current_frames;
      last_frame_time_ns = now_ns;
    } else if (fallback_interval_ms > 0.0 && count == 0U && current_frames > 0U) {
      PushSampleLocked(fallback_interval_ms);
    }
  }

  void Reset() noexcept {
    std::scoped_lock lock(mutex);
    frame_times_ms.fill(0.0);
    write_idx = 0U;
    count = 0U;
    last_observed_frames = 0U;
    last_frame_time_ns = xello::base::QueryHostUptimeNs();
    last_fps = 0.0;
    last_frame_time_ms = 0.0;
  }
};

// Ref-counted gate protecting retained CAMetalLayer* ownership & asynchronous main-queue attaches
// against teardown/detach races (CRIT-2 & CRIT-3).
struct LayerGate {
  std::mutex mutex;
  void* retained_layer = nullptr;
  bool shutting_down = false;
  bool profile_ready = true;
  float last_edr_headroom = 1.0F;
};

// Pause barrier parked on KernelState::dpc_dispatcher() while paused ([P2-BRG-03]) so VBlank ISRs
// and TimerWheel DPC callbacks cannot execute guest code while paused, without discarding armed
// timers or ever blocking shutdown.
struct DpcPauseGate {
  std::mutex mutex;
  std::condition_variable cv;
  bool paused = false;

  void Engage() {
    std::scoped_lock lock(mutex);
    paused = true;
  }

  void Release() {
    {
      std::scoped_lock lock(mutex);
      paused = false;
    }
    cv.notify_all();
  }

  void WaitWhilePaused(const std::weak_ptr<xello::kernel::KernelState>& weak_ks) {
    std::unique_lock lock(mutex);
    while (paused) {
      if (const auto ks = weak_ks.lock();
          ks == nullptr || ks->IsShuttingDown() || ks->IsTitleTerminationRequested()) {
        break;
      }
      (void)cv.wait_for(lock, std::chrono::milliseconds(2), [this]() { return !paused; });
    }
  }
};

// Teardown-safe timer controller for short dual-motor controller rumble test pulses so
// xello_engine_destroy() and subsystem transitions never race detached threads under ASan/TSan.
class RumblePulseController {
 public:
  void ScheduleStop(std::shared_ptr<xello::runtime::Emulator> emu,
                    std::shared_ptr<xello::hid::MacInputSystem> idle_input,
                    xello::hid::IInputSystem* input, std::uint32_t user_index,
                    std::chrono::milliseconds duration) {
    if (input == nullptr) {
      return;
    }
    std::scoped_lock lock(mutex_);
    if (shutting_down_) {
      return;
    }
    const auto deadline = std::chrono::steady_clock::now() + duration;
    bool updated = false;
    for (ActivePulse& pulse : pending_) {
      if (pulse.input == input && pulse.user_index == user_index) {
        pulse.emu = emu;
        pulse.idle_input = idle_input;
        pulse.stop_at = deadline;
        updated = true;
        break;
      }
    }
    if (!updated) {
      pending_.push_back(ActivePulse{
          .emu = std::move(emu),
          .idle_input = std::move(idle_input),
          .input = input,
          .user_index = user_index,
          .stop_at = deadline,
      });
    }
    if (!worker_.joinable()) {
      worker_ = std::thread([this]() { WorkerLoop(); });
    }
    cv_.notify_all();
  }

  void CancelPending() {
    std::vector<ActivePulse> to_zero;
    {
      std::unique_lock lock(mutex_);
      to_zero.swap(pending_);
      cv_.notify_all();
      drain_cv_.wait(lock, [this]() { return in_flight_stops_ == 0U; });
    }
    ZeroMotors(to_zero);
  }

  void CancelAllAndJoin() {
    std::vector<ActivePulse> to_zero;
    {
      std::scoped_lock lock(mutex_);
      shutting_down_ = true;
      to_zero.swap(pending_);
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    ZeroMotors(to_zero);
  }

 private:
  struct ActivePulse {
    std::shared_ptr<xello::runtime::Emulator> emu;
    std::shared_ptr<xello::hid::MacInputSystem> idle_input;
    xello::hid::IInputSystem* input = nullptr;
    std::uint32_t user_index = 0U;
    std::chrono::steady_clock::time_point stop_at{};
  };

  static void ZeroMotors(std::vector<ActivePulse>& pulses) {
    const xello::hid::XInputVibration zero{.left_motor_speed = 0U, .right_motor_speed = 0U};
    for (ActivePulse& pulse : pulses) {
      if (pulse.input != nullptr) {
        (void)pulse.input->SetState(pulse.user_index, zero);
      }
    }
    pulses.clear();
  }

  void WorkerLoop() {
    std::unique_lock lock(mutex_);
    while (!shutting_down_) {
      if (pending_.empty()) {
        cv_.wait(lock, [this]() { return shutting_down_ || !pending_.empty(); });
        continue;
      }
      auto next_deadline = pending_.front().stop_at;
      for (const ActivePulse& pulse : pending_) {
        if (pulse.stop_at < next_deadline) {
          next_deadline = pulse.stop_at;
        }
      }
      (void)cv_.wait_until(lock, next_deadline, [this, next_deadline]() {
        if (shutting_down_ || pending_.empty()) {
          return true;
        }
        return std::ranges::any_of(
            pending_, [next_deadline](const ActivePulse& p) { return p.stop_at < next_deadline; });
      });
      if (shutting_down_) {
        break;
      }
      const auto now = std::chrono::steady_clock::now();
      std::vector<ActivePulse> expired;
      for (auto it = pending_.begin(); it != pending_.end();) {
        if (it->stop_at <= now) {
          expired.push_back(std::move(*it));
          it = pending_.erase(it);
        } else {
          ++it;
        }
      }
      if (!expired.empty()) {
        ++in_flight_stops_;
        lock.unlock();
        ZeroMotors(expired);
        lock.lock();
        --in_flight_stops_;
        if (in_flight_stops_ == 0U) {
          drain_cv_.notify_all();
        }
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable drain_cv_;
  std::vector<ActivePulse> pending_;
  std::thread worker_;
  std::size_t in_flight_stops_ = 0U;
  bool shutting_down_ = false;
};

struct ActiveMacInputRef {
  std::shared_ptr<xello::runtime::Emulator> emu;
  std::shared_ptr<xello::hid::MacInputSystem> idle_input;
  xello::hid::MacInputSystem* input = nullptr;
};

// Shared inline template helper: writes into the requested precedence layer while protecting
// CLI/Env overrides against global writes and clearing stale idle runtime overrides.
template <typename T>
[[nodiscard]] bool SetBridgeCVar(std::string_view section, std::string_view name, T default_value,
                                 T value, xello::base::CVarSource source,
                                 bool session_active = false) {
  auto& reg = xello::base::CVarRegistry::Instance();
  auto cvar = reg.Register<T>(section, name, std::move(default_value));
  const xello::base::CVarSource cur_src = cvar.Source();
  // Never clobber explicit CLI or Env overrides when writing global Settings config.
  if (source != xello::base::CVarSource::kRuntimeOverride &&
      (cur_src == xello::base::CVarSource::kEnv || cur_src == xello::base::CVarSource::kCli)) {
    return false;
  }
  // When writing global config while IDLE, clear any leftover runtime override on this key so
  // global settings take effect immediately.
  if (!session_active && source == xello::base::CVarSource::kGlobalToml) {
    (void)cvar.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
  }
  // Layered CVarEntry records `value` in `layers[source]` without clobbering an active higher
  // layer (e.g., kProfileToml or kRuntimeOverride while a title is running).
  (void)cvar.Set(std::move(value), source);
  return true;
}

template <typename EmuT>
void ForwardResolutionScale(EmuT* emu, std::uint32_t scale) noexcept {
  if (emu == nullptr) {
    return;
  }
  if constexpr (requires { emu->SetResolutionScale(scale); }) {
    emu->SetResolutionScale(scale);
  } else if (xello::gpu::IGraphicsSystem* gfx = emu->graphics_system(); gfx != nullptr) {
    gfx->SetResolutionScale(scale);
  }
}

template <typename EmuT>
void ForwardNeuralOpticalFlow(EmuT* emu, bool enabled) noexcept {
  if (emu == nullptr) {
    return;
  }
  if constexpr (requires { emu->SetNeuralOpticalFlowEnabled(enabled); }) {
    emu->SetNeuralOpticalFlowEnabled(enabled);
  }
}

template <typename EmuT>
[[nodiscard]] std::optional<bool> QueryEmulatorNeuralOpticalFlow(const EmuT* emu) noexcept {
  if (emu == nullptr) {
    return std::nullopt;
  }
  if constexpr (requires { emu->IsNeuralOpticalFlowEnabled(); }) {
    return emu->IsNeuralOpticalFlowEnabled();
  }
  return std::nullopt;
}

template <typename SnapT>
void PopulateNeuralOpticalFlowTelemetry(const SnapT& snap, XelloPerformanceTelemetry* out,
                                        bool fallback_enabled) noexcept {
  if constexpr (requires { snap.metalfx_last_optical_flow_gpu_ms; }) {
    out->metalfx_last_optical_flow_gpu_ms = snap.metalfx_last_optical_flow_gpu_ms;
  }
  if constexpr (requires { snap.metalfx_optical_flow_passes; }) {
    out->metalfx_optical_flow_passes = snap.metalfx_optical_flow_passes;
  }
  if constexpr (requires { snap.neural_optical_flow_enabled; }) {
    out->neural_optical_flow_enabled = snap.neural_optical_flow_enabled ? 1U : 0U;
  } else {
    out->neural_optical_flow_enabled = fallback_enabled ? 1U : 0U;
  }
  if constexpr (requires { snap.neural_optical_flow_active; }) {
    out->neural_optical_flow_active = snap.neural_optical_flow_active ? 1U : 0U;
  }
}

template <typename NetT>
[[nodiscard]] std::uint32_t QueryMacNetworkActiveSocketCount(const NetT* net) noexcept {
  if (net == nullptr) {
    return 0U;
  }
  if constexpr (requires { net->ActiveSocketCount(); }) {
    return static_cast<std::uint32_t>(net->ActiveSocketCount());
  }
  return 0U;
}

// Core bridge helpers (defined in xello_bridge.cc).
[[nodiscard]] bool IsOnMainThread() noexcept;
[[nodiscard]] std::string ToLowerAscii(std::string_view input);
[[nodiscard]] xello::base::CVarSource ToCppCVarSource(XelloCVarSource source) noexcept;
[[nodiscard]] XelloCVarSource ToBridgeCVarSource(uint8_t is_runtime_override) noexcept;
[[nodiscard]] bool IsEngineSessionActive(const XelloEngine* engine) noexcept;
[[nodiscard]] std::string NormalizeRelativeXexPath(std::string_view raw);
[[nodiscard]] std::string BuildGameVfsPath(std::string_view normalized_rel_path);
void CopyCStringBounded(char* dst, std::size_t dst_size, std::string_view src) noexcept;
[[nodiscard]] std::shared_ptr<xello::runtime::Emulator> AcquireEmulator(
    const XelloEngine* engine) noexcept;
[[nodiscard]] xello::hid::MacInputSystem* GetMacInputSystem(
    const xello::runtime::Emulator* emu) noexcept;
[[nodiscard]] ActiveMacInputRef AcquireActiveMacInput(const XelloEngine* engine);
void ShutdownAndReleaseIdleInput(const XelloEngine* engine);
void InstallGuideCallbackOnMacInput(xello::hid::MacInputSystem* mac_input,
                                    const std::shared_ptr<CallbackHub>& hub);
void InstallGuideCallbackOnEmulator(xello::runtime::Emulator* emu,
                                    const std::shared_ptr<CallbackHub>& hub);
void InstallFramePresentCallbackOnEmulator(xello::runtime::Emulator* emu,
                                           const std::shared_ptr<FrameTimingHub>& timing);
[[nodiscard]] XelloGuideButtonAction ToBridgeGuideAction(
    xello::hid::GuideButtonAction action) noexcept;
[[nodiscard]] XelloEdramMode ToBridgeEdramMode(xello::gpu::metal4::EdramModeOverride mode) noexcept;
[[nodiscard]] XelloReadbackMode ToBridgeReadbackMode(
    xello::gpu::metal4::ReadbackMode mode) noexcept;

// Settings helpers (defined in bridge_settings.cc).
void RegisterResolutionScaleCVar();
void RegisterNeuralOpticalFlowCVar();
[[nodiscard]] bool QueryNeuralOpticalFlowCVar() noexcept;
[[nodiscard]] std::uint32_t QueryResolutionScaleCVar() noexcept;
[[nodiscard]] std::uint32_t QueryLeftDeadzoneCVar() noexcept;
[[nodiscard]] std::uint32_t QueryRightDeadzoneCVar() noexcept;
[[nodiscard]] std::uint32_t QueryTriggerThresholdCVar() noexcept;
void ApplyDeadzonesToMacInput(xello::hid::MacInputSystem* mac_input);
void EnsureBridgeAndCoreCVarsRegistered();
void ClearAllRuntimeOverrides(XelloEngine* engine);
void SyncGlobalCVarsBeforeTitleLaunch(const XelloEngine* engine);
void ApplyNonLayerPreferencesToEmulator(const XelloEngine* engine, xello::runtime::Emulator* emu);
void ApplyEffectiveLayerPresentationSettings(xello::runtime::Emulator* emu, bool engine_hdr_edr,
                                             bool hdr_is_runtime_override,
                                             std::uint32_t engine_target_fps,
                                             bool fps_is_runtime_override);

// Lifecycle & main-queue presentation helpers (defined in bridge_lifecycle.cc).
void ScheduleMainThreadLayerAttachIfPresent(XelloEngine* engine,
                                            const std::shared_ptr<xello::runtime::Emulator>& emu);
void DispatchMainQueueDetachThenOffload(std::shared_ptr<xello::runtime::Emulator> emu);
void ReleaseReplacedEmulatorSafely(std::shared_ptr<xello::runtime::Emulator> old_emu);
void ShutdownAndReleaseCurrentEmulator(XelloEngine* engine, bool honor_stop_request);
void SetDisplayLinkPausedThreadSafe(const std::shared_ptr<xello::runtime::Emulator>& emu,
                                    bool paused);
void ResumePausedResources(XelloEngine* engine,
                           const std::shared_ptr<xello::runtime::Emulator>& emu);

// Package inspection helper (defined in bridge_package_probe.cc).
[[nodiscard]] int32_t InspectGamePackageInternal(const std::filesystem::path& pkg_path,
                                                 const std::filesystem::path& primary_profiles_dir,
                                                 const std::filesystem::path& fallback_profiles_dir,
                                                 XelloGameMetadata* out_meta,
                                                 std::string* out_error,
                                                 std::string_view xex_relative_path = {});

}  // namespace xello::bridge::detail

struct XelloEngine {
  std::shared_ptr<xello::runtime::Emulator> emulator;
  std::mutex lifecycle_mutex;
  mutable std::shared_mutex emulator_rw_mutex;

  // Lightweight lazy idle input system so Operate-mode controller/Guide-button queries work
  // immediately without allocating a 512 MiB UMA + Metal + AUHAL Emulator on cold launch (BUG-16).
  mutable std::mutex idle_input_mutex;
  mutable std::shared_ptr<xello::hid::MacInputSystem> idle_input;

  std::shared_ptr<xello::bridge::detail::CallbackHub> callbacks =
      std::make_shared<xello::bridge::detail::CallbackHub>();
  std::shared_ptr<xello::bridge::detail::FrameTimingHub> frame_timing =
      std::make_shared<xello::bridge::detail::FrameTimingHub>();
  std::shared_ptr<xello::bridge::detail::LayerGate> layer_gate =
      std::make_shared<xello::bridge::detail::LayerGate>();
  std::shared_ptr<xello::bridge::detail::DpcPauseGate> dpc_pause_gate =
      std::make_shared<xello::bridge::detail::DpcPauseGate>();
  mutable xello::bridge::detail::RumblePulseController rumble_pulses;

  std::thread session_thread;
  std::mutex state_mutex;
  std::atomic<XelloSessionState> session_state{XELLO_SESSION_IDLE};
  std::atomic<bool> stop_requested{false};

  std::mutex pause_mutex;
  bool is_paused = false;
  bool paused_vblank_stopped = false;
  std::vector<std::uint32_t> suspended_thread_ids;

  mutable std::mutex meta_mutex;
  std::string last_title_path;
  std::string last_xex_relative_path;
  std::string last_profiles_dir;
  std::string user_profiles_dir;
  std::string last_patches_dir;
  std::string patch_overrides_dir;
  std::string active_title_name;
  std::string last_error;
  std::uint32_t active_title_id = 0U;
  std::uint32_t active_media_id = 0U;
  std::uint64_t last_compiled_functions = 0U;
  std::uint64_t last_hle_calls_total = 0U;
  std::uint64_t pre_launch_compiled_functions = 0U;

  // Layered per-setting state ([P0-BRG-02]): global_value vs transient runtime_override.
  xello::bridge::detail::LayeredSetting<bool> audio_muted{};
  xello::bridge::detail::LayeredSetting<bool> audio_force_stereo{};
  xello::bridge::detail::LayeredSetting<xello::gpu::metal4::UpscalerMode> upscaler_mode{};
  xello::bridge::detail::LayeredSetting<xello::gpu::metal4::EdramModeOverride> edram_mode{};
  xello::bridge::detail::LayeredSetting<xello::gpu::metal4::ReadbackMode> readback_mode{};
  xello::bridge::detail::LayeredSetting<std::uint32_t> license_mask{};
  xello::bridge::detail::LayeredSetting<bool> frame_interpolation_enabled{};
  xello::bridge::detail::LayeredSetting<bool> neural_optical_flow_enabled{};
  xello::bridge::detail::LayeredSetting<bool> hdr_edr_enabled{};
  xello::bridge::detail::LayeredSetting<std::uint32_t> target_fps{};
  xello::bridge::detail::LayeredSetting<std::uint32_t> resolution_scale{};
  xello::bridge::detail::LayeredSetting<bool> rumble_enabled{};
  xello::bridge::detail::LayeredSetting<std::uint32_t> left_deadzone{};
  xello::bridge::detail::LayeredSetting<std::uint32_t> right_deadzone{};
  xello::bridge::detail::LayeredSetting<std::uint32_t> trigger_threshold{};
  xello::bridge::detail::LayeredSetting<bool> aot_cache_enabled{};
  xello::bridge::detail::LayeredSetting<bool> shader_cache_enabled{};
  xello::bridge::detail::LayeredSetting<XelloNetworkMode> network_mode{};
  std::filesystem::path pending_gpu_trace_path;
};
