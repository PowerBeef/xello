// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/bridge/xello_bridge.h"

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_audio_system.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/host_telemetry.h"
#include "xello/base/threading.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/content_manager.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/net/mac_network_system.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/patcher.h"
#include "xello/runtime/playtest_harness.h"
#include "xello/runtime/telemetry.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"

#include <CoreFoundation/CoreFoundation.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <pthread.h>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <toml++/toml.hpp>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t k_frame_ring_capacity = 120U;
constexpr std::uint32_t k_base_rt_width = 1280U;
constexpr std::uint32_t k_base_rt_height = 720U;
constexpr std::uint32_t k_min_resolution_scale = 1U;
constexpr std::uint32_t k_max_resolution_scale = 3U;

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

}  // namespace

struct XelloEngine {
  std::shared_ptr<xello::runtime::Emulator> emulator;
  std::mutex lifecycle_mutex;
  mutable std::shared_mutex emulator_rw_mutex;

  // Lightweight lazy idle input system so Operate-mode controller/Guide-button queries work
  // immediately without allocating a 512 MiB UMA + Metal + AUHAL Emulator on cold launch (BUG-16).
  mutable std::mutex idle_input_mutex;
  mutable std::shared_ptr<xello::hid::MacInputSystem> idle_input;

  std::shared_ptr<CallbackHub> callbacks = std::make_shared<CallbackHub>();
  std::shared_ptr<FrameTimingHub> frame_timing = std::make_shared<FrameTimingHub>();
  std::shared_ptr<LayerGate> layer_gate = std::make_shared<LayerGate>();
  mutable RumblePulseController rumble_pulses;

  std::thread session_thread;
  std::mutex state_mutex;
  std::atomic<XelloSessionState> session_state{XELLO_SESSION_IDLE};
  std::atomic<bool> stop_requested{false};

  std::mutex pause_mutex;
  bool is_paused = false;
  std::vector<std::uint32_t> suspended_thread_ids;

  mutable std::mutex meta_mutex;
  std::string last_title_path;
  std::string last_xex_relative_path;
  std::string last_profiles_dir;
  std::string last_patches_dir;
  std::string patch_overrides_dir;
  std::string active_title_name;
  std::string last_error;
  std::uint32_t active_title_id = 0U;
  std::uint32_t active_media_id = 0U;
  std::uint64_t last_compiled_functions = 0U;
  std::uint64_t last_hle_calls_total = 0U;
  std::uint64_t pre_launch_compiled_functions = 0U;

  bool audio_muted = false;
  bool audio_muted_is_configured = false;
  bool audio_muted_is_runtime_override = false;
  bool audio_force_stereo = false;
  bool audio_force_stereo_is_configured = false;
  bool audio_force_stereo_is_runtime_override = false;
  xello::gpu::metal4::UpscalerMode upscaler_mode = xello::gpu::metal4::UpscalerMode::kSpatial;
  bool upscaler_mode_is_configured = false;
  bool upscaler_mode_is_runtime_override = false;
  xello::gpu::metal4::EdramModeOverride edram_mode = xello::gpu::metal4::EdramModeOverride::kAuto;
  bool edram_mode_is_configured = false;
  bool edram_mode_is_runtime_override = false;
  xello::gpu::metal4::ReadbackMode readback_mode = xello::gpu::metal4::ReadbackMode::kAuto;
  bool readback_mode_is_configured = false;
  bool readback_mode_is_runtime_override = false;
  bool license_mask_is_configured = false;
  bool license_mask_is_runtime_override = false;
  std::uint32_t license_mask = xello::kernel::xam::default_offline_license_mask;
  bool frame_interpolation_enabled = false;
  bool frame_interpolation_is_configured = false;
  bool frame_interpolation_is_runtime_override = false;
  bool neural_optical_flow_enabled = false;
  bool neural_optical_flow_is_configured = false;
  bool neural_optical_flow_is_runtime_override = false;
  bool hdr_edr_enabled = true;
  bool hdr_edr_is_configured = false;
  bool hdr_edr_is_runtime_override = false;
  std::uint32_t target_fps = 120U;
  bool target_fps_is_configured = false;
  bool target_fps_is_runtime_override = false;
  std::uint32_t resolution_scale = 1U;
  bool resolution_scale_is_configured = false;
  bool resolution_scale_is_runtime_override = false;
  bool rumble_enabled = true;
  bool rumble_is_configured = false;
  bool rumble_is_runtime_override = false;
  bool aot_cache_enabled = true;
  bool aot_cache_is_configured = false;
  bool aot_cache_is_runtime_override = false;
  bool shader_cache_enabled = true;
  bool shader_cache_is_configured = false;
  bool shader_cache_is_runtime_override = false;
  XelloNetworkMode network_mode = XELLO_NETWORK_MODE_OFFLINE;
  bool network_mode_is_configured = false;
  bool network_mode_is_runtime_override = false;
  std::filesystem::path pending_gpu_trace_path;
};

namespace {

namespace fs = std::filesystem;

std::atomic<std::uint64_t> g_profile_write_seq{0U};

[[nodiscard]] bool IsOnMainThread() noexcept {
  return ::pthread_main_np() != 0;
}

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] xello::base::CVarSource ToCppCVarSource(XelloCVarSource source) noexcept {
  return (source == XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) ? xello::base::CVarSource::kRuntimeOverride
                                                        : xello::base::CVarSource::kGlobalToml;
}

[[nodiscard]] bool IsEngineSessionActive(const XelloEngine* engine) noexcept {
  if (engine == nullptr) {
    return false;
  }
  const XelloSessionState st = engine->session_state.load(std::memory_order_acquire);
  return st == XELLO_SESSION_LOADING || st == XELLO_SESSION_RUNNING || st == XELLO_SESSION_PAUSED;
}

template <typename T>
[[nodiscard]] bool SetBridgeCVar(std::string_view section, std::string_view name, T default_value,
                                 T value, xello::base::CVarSource source,
                                 bool preserve_active_profile = false) {
  auto& reg = xello::base::CVarRegistry::Instance();
  auto cvar = reg.Register<T>(section, name, std::move(default_value));
  const xello::base::CVarSource cur_src = cvar.Source();
  // Never clobber explicit CLI or Env overrides when writing global Settings config.
  if (source != xello::base::CVarSource::kRuntimeOverride &&
      (cur_src == xello::base::CVarSource::kEnv || cur_src == xello::base::CVarSource::kCli)) {
    return false;
  }
  // Never clobber an active per-title profile (kProfileToml) with global preferences (kGlobalToml).
  if (preserve_active_profile && source == xello::base::CVarSource::kGlobalToml &&
      cur_src == xello::base::CVarSource::kProfileToml) {
    return true;
  }
  if (static_cast<std::uint8_t>(source) < static_cast<std::uint8_t>(cur_src)) {
    cvar.ResetToDefault();
  }
  return cvar.Set(std::move(value), source);
}

[[nodiscard]] XelloCVarSource ToBridgeCVarSource(uint8_t is_runtime_override) noexcept {
  return (is_runtime_override != 0U) ? XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE
                                     : XELLO_CVAR_SOURCE_GLOBAL_CONFIG;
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

void RegisterResolutionScaleCVar() {
  auto& reg = xello::base::CVarRegistry::Instance();
  if (!reg.Find("gpu.resolution_scale").has_value()) {
    (void)reg.Register<std::int64_t>("gpu", "resolution_scale", 1,
                                     "Internal resolution multiplier (1 = 720p, 2 = 1440p, "
                                     "3 = 2160p)");
  }
}

void RegisterNeuralOpticalFlowCVar() {
  auto& reg = xello::base::CVarRegistry::Instance();
  if (!reg.Find("gpu.neural_optical_flow").has_value()) {
    (void)reg.Register<bool>(
        "gpu", "neural_optical_flow", false,
        "Enable opt-in Apple10+ (M5/M6) Metal 4.1 neural optical flow motion estimation");
  }
}

[[nodiscard]] bool QueryNeuralOpticalFlowCVar() noexcept {
  try {
    RegisterNeuralOpticalFlowCVar();
    return xello::base::CVarRegistry::Instance()
        .Get<bool>("gpu.neural_optical_flow")
        .value_or(false);
  } catch (...) {
    return false;
  }
}

void EnsureBridgeAndCoreCVarsRegistered() {
  auto& reg = xello::base::CVarRegistry::Instance();
  xello::runtime::RegisterRuntimeCVars();
  xello::memory::RegisterMemoryCVars();
  xello::cpu::hir::RegisterHirCVars();
  xello::cpu::a64::RegisterA64CVars();
  xello::cpu::aot::RegisterAotCVars();
  xello::gpu::metal4::RegisterEdramModeCVar();
  xello::gpu::metal4::RegisterReadbackModeCVar();
  xello::gpu::metal4::RegisterHalfPixelOffsetCVar();
  xello::gpu::metal4::RegisterMetalFxCVars();
  xello::gpu::metal4::RegisterTextureCacheCVars();
  xello::gpu::metal4::RegisterShaderCacheCVars();
  RegisterResolutionScaleCVar();
  RegisterNeuralOpticalFlowCVar();
  (void)xello::apu::RegisterApuCVars();
  xello::hid::EnsureHidCVarsRegistered();
  xello::net::RegisterNetworkCVars();
  (void)xello::kernel::xam::QueryLicenseMaskCVar();

  if (!reg.Find("gpu.clear_memory_page_state").has_value()) {
    (void)reg.Register<bool>(
        "gpu", "clear_memory_page_state", false,
        "Force texture re-untile whenever guest 4 KiB pages are dirtied (bypass CRC32 skip)");
  }
  if (!reg.Find("gpu.capture_frame").has_value()) {
    (void)reg.Register<std::int64_t>("gpu", "capture_frame", -1,
                                     "Optional frame index to capture into a .gputrace document");
  }
  if (!reg.Find("gpu.capture_output").has_value()) {
    (void)reg.Register<std::string>("gpu", "capture_output", std::string{},
                                    "Optional output path for .gputrace frame capture");
  }
  if (!reg.Find("general.log_level").has_value()) {
    (void)reg.Register<std::string>("general", "log_level", std::string("info"),
                                    "Log verbosity level");
  }
  if (!reg.Find("general.enable_os_log").has_value()) {
    (void)reg.Register<bool>("general", "enable_os_log", true, "Emit macOS Unified Logging");
  }
  if (!reg.Find("general.enable_signposts").has_value()) {
    (void)reg.Register<bool>("general", "enable_signposts", true, "Emit os_signpost intervals");
  }
  if (!reg.Find("xex.retail_key").has_value()) {
    (void)reg.Register<std::string>("xex", "retail_key", std::string{},
                                    "Optional 32-hex AES-128 XEX2 retail master key override");
  }
}

[[nodiscard]] std::uint32_t QueryResolutionScaleCVar() noexcept {
  try {
    RegisterResolutionScaleCVar();
    if (const auto val =
            xello::base::CVarRegistry::Instance().Get<std::int64_t>("gpu.resolution_scale");
        val.has_value()) {
      const auto clamped =
          std::clamp<std::int64_t>(*val, k_min_resolution_scale, k_max_resolution_scale);
      return static_cast<std::uint32_t>(clamped);
    }
  } catch (...) {
    return 1U;
  }
  return 1U;
}

[[nodiscard]] XelloGuideButtonAction ToBridgeGuideAction(
    xello::hid::GuideButtonAction action) noexcept {
  static_assert(static_cast<uint8_t>(xello::hid::GuideButtonAction::kUnknown) ==
                static_cast<uint8_t>(XELLO_GUIDE_BUTTON_ACTION_UNKNOWN));
  static_assert(static_cast<uint8_t>(xello::hid::GuideButtonAction::kSystemDefault) ==
                static_cast<uint8_t>(XELLO_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT));
  static_assert(static_cast<uint8_t>(xello::hid::GuideButtonAction::kDeferToApp) ==
                static_cast<uint8_t>(XELLO_GUIDE_BUTTON_ACTION_DEFER_TO_APP));
  static_assert(static_cast<uint8_t>(xello::hid::GuideButtonAction::kDisabled) ==
                static_cast<uint8_t>(XELLO_GUIDE_BUTTON_ACTION_DISABLED));
  const auto raw = static_cast<uint8_t>(action);
  return (raw <= static_cast<uint8_t>(XELLO_GUIDE_BUTTON_ACTION_DISABLED))
             ? static_cast<XelloGuideButtonAction>(raw)
             : XELLO_GUIDE_BUTTON_ACTION_UNKNOWN;
}

[[nodiscard]] XelloEdramMode ToBridgeEdramMode(
    xello::gpu::metal4::EdramModeOverride mode) noexcept {
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::EdramModeOverride::kAuto) ==
                static_cast<uint8_t>(XELLO_EDRAM_MODE_AUTO));
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::EdramModeOverride::kTierA) ==
                static_cast<uint8_t>(XELLO_EDRAM_MODE_TIER_A));
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::EdramModeOverride::kTierB) ==
                static_cast<uint8_t>(XELLO_EDRAM_MODE_TIER_B));
  const auto raw = static_cast<uint8_t>(mode);
  return (raw <= static_cast<uint8_t>(XELLO_EDRAM_MODE_TIER_B)) ? static_cast<XelloEdramMode>(raw)
                                                                : XELLO_EDRAM_MODE_AUTO;
}

[[nodiscard]] XelloReadbackMode ToBridgeReadbackMode(
    xello::gpu::metal4::ReadbackMode mode) noexcept {
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::ReadbackMode::kAuto) ==
                static_cast<uint8_t>(XELLO_READBACK_MODE_AUTO));
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::ReadbackMode::kNone) ==
                static_cast<uint8_t>(XELLO_READBACK_MODE_NONE));
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::ReadbackMode::kFast) ==
                static_cast<uint8_t>(XELLO_READBACK_MODE_FAST));
  static_assert(static_cast<uint8_t>(xello::gpu::metal4::ReadbackMode::kFull) ==
                static_cast<uint8_t>(XELLO_READBACK_MODE_FULL));
  const auto raw = static_cast<uint8_t>(mode);
  return (raw <= static_cast<uint8_t>(XELLO_READBACK_MODE_FULL))
             ? static_cast<XelloReadbackMode>(raw)
             : XELLO_READBACK_MODE_AUTO;
}

[[nodiscard]] std::string NormalizeRelativeXexPath(std::string_view raw) {
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.front())) != 0) {
    raw.remove_prefix(1U);
  }
  while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back())) != 0) {
    raw.remove_suffix(1U);
  }
  if (raw.empty()) {
    return {};
  }
  std::string out;
  out.reserve(raw.size());
  for (const char ch : raw) {
    out.push_back((ch == '\\') ? '/' : ch);
  }
  const std::string lower = ToLowerAscii(out);
  if (lower.starts_with("game:/")) {
    out.erase(0U, 6U);
  } else if (lower.starts_with("game:")) {
    out.erase(0U, 5U);
  }
  while (!out.empty() && out.front() == '/') {
    out.erase(out.begin());
  }
  while (!out.empty() && out.back() == '/') {
    out.pop_back();
  }
  std::string cleaned;
  cleaned.reserve(out.size());
  std::size_t pos = 0U;
  while (pos < out.size()) {
    const std::size_t slash = out.find('/', pos);
    const std::string_view seg = (slash == std::string::npos)
                                     ? std::string_view(out).substr(pos)
                                     : std::string_view(out).substr(pos, slash - pos);
    if (seg == "..") {
      return {};
    }
    if (!seg.empty() && seg != ".") {
      if (!cleaned.empty()) {
        cleaned.push_back('/');
      }
      cleaned.append(seg);
    }
    if (slash == std::string::npos) {
      break;
    }
    pos = slash + 1U;
  }
  return cleaned;
}

[[nodiscard]] std::string BuildGameVfsPath(std::string_view normalized_rel_path) {
  std::string vfs_path = "game:\\";
  vfs_path.reserve(vfs_path.size() + normalized_rel_path.size());
  for (const char ch : normalized_rel_path) {
    vfs_path.push_back((ch == '/') ? '\\' : ch);
  }
  return vfs_path;
}

struct DiscoveredExecutable {
  std::string relative_path;
  std::uint32_t title_id = 0U;
  std::size_t depth = 0U;
  bool is_root_default = false;
};

void CollectVfsExecutables(const xello::vfs::VfsEntry* entry, const std::string& prefix,
                           std::size_t depth, std::size_t* visited_count,
                           std::vector<DiscoveredExecutable>* out) {
  constexpr std::size_t k_max_depth = 6U;
  constexpr std::size_t k_max_visited = 8192U;
  if (entry == nullptr || depth > k_max_depth || *visited_count >= k_max_visited) {
    return;
  }
  for (const auto& child : entry->children()) {
    if (*visited_count >= k_max_visited) {
      break;
    }
    ++(*visited_count);
    const std::string rel = prefix.empty() ? child->name() : (prefix + "/" + child->name());
    if (child->is_directory()) {
      CollectVfsExecutables(child.get(), rel, depth + 1U, visited_count, out);
    } else {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        DiscoveredExecutable item{};
        item.relative_path = rel;
        item.depth = depth;
        item.is_root_default = (depth == 0U && lower == "default.xex");
        out->push_back(std::move(item));
      }
    }
  }
}

// UTF-8 continuation-byte safe bounded copy: never splits a multi-byte UTF-8 codepoint (HIGH-5).
void CopyCStringBounded(char* dst, std::size_t dst_size, std::string_view src) noexcept {
  if (dst == nullptr || dst_size == 0U) {
    return;
  }
  std::size_t copy_len = std::min(src.size(), dst_size - 1U);
  if (copy_len < src.size() && copy_len > 0U) {
    std::size_t lead = copy_len;
    while (lead > 0U && (static_cast<unsigned char>(src[lead - 1U]) & 0xC0U) == 0x80U) {
      --lead;
    }
    if (lead == 0U) {
      copy_len = 0U;
    } else {
      const auto lead_byte = static_cast<unsigned char>(src[lead - 1U]);
      std::size_t expected_len = 1U;
      if ((lead_byte & 0x80U) == 0x00U) {
        expected_len = 1U;
      } else if ((lead_byte & 0xE0U) == 0xC0U) {
        expected_len = 2U;
      } else if ((lead_byte & 0xF0U) == 0xE0U) {
        expected_len = 3U;
      } else if ((lead_byte & 0xF8U) == 0xF0U) {
        expected_len = 4U;
      } else {
        expected_len = 0U;
      }
      const std::size_t actual_len = copy_len - (lead - 1U);
      if (expected_len == 0U || actual_len < expected_len) {
        copy_len = lead - 1U;
      }
    }
  }
  if (copy_len > 0U) {
    std::memcpy(dst, src.data(), copy_len);
  }
  dst[copy_len] = '\0';
}

// Brief shared-lock snapshot of active Emulator so readers NEVER stall across slow Initialize()
// or Shutdown() (CRIT-1).
[[nodiscard]] std::shared_ptr<xello::runtime::Emulator> AcquireEmulator(
    const XelloEngine* engine) noexcept {
  if (engine == nullptr) {
    return nullptr;
  }
  std::shared_ptr<xello::runtime::Emulator> emu;
  {
    std::shared_lock lock(engine->emulator_rw_mutex);
    emu = engine->emulator;
  }
  if (emu == nullptr || !emu->IsInitialized()) {
    return nullptr;
  }
  return emu;
}

[[nodiscard]] xello::hid::MacInputSystem* GetMacInputSystem(
    const xello::runtime::Emulator* emu) noexcept {
  return (emu != nullptr) ? dynamic_cast<xello::hid::MacInputSystem*>(emu->input_system())
                          : nullptr;
}

[[nodiscard]] std::uint64_t QueryResidentMemoryBytes() noexcept {
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                  &count) == KERN_SUCCESS) {
    return static_cast<std::uint64_t>(vm_info.phys_footprint);
  }
  return 0ULL;
}

// Records a state transition under state_mutex without invoking user callbacks under any lock.
[[nodiscard]] bool RecordStateTransitionLocked(
    XelloEngine* engine, XelloSessionState new_state,
    std::optional<XelloSessionState> required_current = std::nullopt,
    bool require_not_stopping = false) noexcept {
  std::scoped_lock lock(engine->state_mutex);
  const XelloSessionState cur = engine->session_state.load(std::memory_order_acquire);
  if (require_not_stopping && engine->stop_requested.load(std::memory_order_acquire)) {
    return false;
  }
  if (required_current.has_value() && cur != *required_current) {
    return false;
  }
  if (cur == new_state) {
    return false;
  }
  engine->session_state.store(new_state, std::memory_order_release);
  return true;
}

void TransitionSessionState(XelloEngine* engine, XelloSessionState new_state,
                            std::optional<XelloSessionState> required_current = std::nullopt,
                            bool require_not_stopping = false) {
  if (RecordStateTransitionLocked(engine, new_state, required_current, require_not_stopping)) {
    engine->callbacks->InvokeState(new_state);
  }
}

void NotifySessionStates(XelloEngine* engine, const std::vector<XelloSessionState>& states) {
  for (const XelloSessionState state : states) {
    engine->callbacks->InvokeState(state);
  }
}

// ============================================================================
// Main-Queue CoreAnimation / AppKit Dispatch Helpers (CRIT-2 & CRIT-3)
// ============================================================================

struct MainQueueAttachTask {
  std::weak_ptr<xello::runtime::Emulator> weak_emu;
  std::shared_ptr<LayerGate> gate;
  void* retained_layer = nullptr;
  bool hdr_edr = true;
  bool hdr_edr_is_runtime_override = false;
  std::uint32_t target_fps = 120U;
  bool target_fps_is_runtime_override = false;
};

void ApplyEffectiveLayerPresentationSettings(xello::runtime::Emulator* emu, bool engine_hdr_edr,
                                             bool hdr_is_runtime_override,
                                             std::uint32_t engine_target_fps,
                                             bool fps_is_runtime_override) {
  if (emu == nullptr || !emu->IsInitialized()) {
    return;
  }
  const xello::gpu::metal4::MetalFxCVarSettings fx_cvars =
      xello::gpu::metal4::GetMetalFxCVarSettings();
  const bool effective_hdr = hdr_is_runtime_override ? engine_hdr_edr : fx_cvars.hdr_edr;
  const std::uint32_t cvar_fps =
      (fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps);
  const std::uint32_t effective_fps = fps_is_runtime_override ? engine_target_fps : cvar_fps;
  emu->SetHdrEdrEnabled(effective_hdr);
  emu->SetTargetFps(effective_fps);
}

void ExecuteMainQueueAttachTask(void* raw_ctx) {
  std::unique_ptr<MainQueueAttachTask> task(static_cast<MainQueueAttachTask*>(raw_ctx));
  if (task == nullptr) {
    return;
  }
  struct LayerReleaser {
    void* layer = nullptr;
    ~LayerReleaser() {
      if (layer != nullptr) {
        ::CFRelease(static_cast<CFTypeRef>(layer));
      }
    }
  } releaser{task->retained_layer};

  bool should_attach = false;
  if (task->gate != nullptr) {
    std::scoped_lock lock(task->gate->mutex);
    should_attach =
        !task->gate->shutting_down && task->gate->retained_layer == task->retained_layer;
  }
  if (!should_attach || task->retained_layer == nullptr) {
    return;
  }
  if (auto emu = task->weak_emu.lock(); emu != nullptr && emu->IsInitialized()) {
    emu->SyncPresentationSettingsOnMainThread();
    ApplyEffectiveLayerPresentationSettings(emu.get(), task->hdr_edr,
                                            task->hdr_edr_is_runtime_override, task->target_fps,
                                            task->target_fps_is_runtime_override);
    (void)emu->AttachPresentationLayer(task->retained_layer);
  }
}

struct OffloadEmulatorTask {
  std::shared_ptr<xello::runtime::Emulator> emu;
};

void ExecuteBackgroundReleaseEmulatorTask(void* raw_ctx) {
  std::unique_ptr<OffloadEmulatorTask> task(static_cast<OffloadEmulatorTask*>(raw_ctx));
  // Destructor drops the last shared_ptr<Emulator> off the main thread.
}

void ExecuteMainQueueDetachThenOffloadTask(void* raw_ctx) {
  std::unique_ptr<OffloadEmulatorTask> task(static_cast<OffloadEmulatorTask*>(raw_ctx));
  if (task == nullptr || task->emu == nullptr) {
    return;
  }
  if (task->emu->IsInitialized()) {
    task->emu->DetachPresentationLayer();
  }
  ::dispatch_async_f(::dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), task.release(),
                     &ExecuteBackgroundReleaseEmulatorTask);
}

void ReleaseReplacedEmulatorSafely(std::shared_ptr<xello::runtime::Emulator> old_emu) {
  if (old_emu == nullptr) {
    return;
  }
  old_emu->SetPostProfileAppliedCallback({});
  if (auto* mac_input = GetMacInputSystem(old_emu.get()); mac_input != nullptr) {
    mac_input->SetGuideButtonCallback(nullptr);
  }
  if (auto* m4 =
          dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(old_emu->graphics_system());
      m4 != nullptr) {
    m4->SetFramePresentCallback(nullptr);
  }
  if (old_emu->HasAttachedPresentationLayer() && !IsOnMainThread()) {
    // Detach CAMetalDisplayLink strictly on main thread, then destroy Emulator on utility queue.
    auto* task = new (std::nothrow) OffloadEmulatorTask{.emu = std::move(old_emu)};
    if (task != nullptr) {
      ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueDetachThenOffloadTask);
    }
    return;
  }
  if (old_emu->HasAttachedPresentationLayer()) {
    old_emu->DetachPresentationLayer();
  }
  old_emu.reset();
}

struct MainQueueDisplayLinkPauseTask {
  std::weak_ptr<xello::runtime::Emulator> weak_emu;
  bool paused = false;
};

void ExecuteMainQueueDisplayLinkPauseTask(void* raw_ctx) {
  std::unique_ptr<MainQueueDisplayLinkPauseTask> task(
      static_cast<MainQueueDisplayLinkPauseTask*>(raw_ctx));
  if (task == nullptr) {
    return;
  }
  if (auto emu = task->weak_emu.lock(); emu != nullptr && emu->IsInitialized()) {
    if (auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
        m4 != nullptr && m4->display_link() != nullptr && m4->HasAttachedPresentationLayer()) {
      m4->display_link()->SetPaused(task->paused);
    }
  }
}

void SetDisplayLinkPausedThreadSafe(const std::shared_ptr<xello::runtime::Emulator>& emu,
                                    bool paused) {
  if (emu == nullptr || !emu->IsInitialized()) {
    return;
  }
  auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
  if (m4 == nullptr || m4->display_link() == nullptr) {
    return;
  }
  if (m4->HasAttachedPresentationLayer() && !IsOnMainThread()) {
    auto* task = new (std::nothrow) MainQueueDisplayLinkPauseTask{
        .weak_emu = emu,
        .paused = paused,
    };
    if (task != nullptr) {
      ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueDisplayLinkPauseTask);
    }
    return;
  }
  m4->display_link()->SetPaused(paused);
}

struct MainQueueHdrTask {
  std::weak_ptr<xello::runtime::Emulator> weak_emu;
  bool enabled = true;
};

void ExecuteMainQueueHdrTask(void* raw_ctx) {
  std::unique_ptr<MainQueueHdrTask> task(static_cast<MainQueueHdrTask*>(raw_ctx));
  if (task == nullptr) {
    return;
  }
  if (auto emu = task->weak_emu.lock(); emu != nullptr && emu->IsInitialized()) {
    emu->SetHdrEdrEnabled(task->enabled);
  }
}

struct MainQueueTargetFpsTask {
  std::weak_ptr<xello::runtime::Emulator> weak_emu;
  std::uint32_t target_fps = 120U;
};

void ExecuteMainQueueTargetFpsTask(void* raw_ctx) {
  std::unique_ptr<MainQueueTargetFpsTask> task(static_cast<MainQueueTargetFpsTask*>(raw_ctx));
  if (task == nullptr) {
    return;
  }
  if (auto emu = task->weak_emu.lock(); emu != nullptr && emu->IsInitialized()) {
    emu->SetTargetFps(task->target_fps);
  }
}

void InstallGuideCallbackOnMacInput(xello::hid::MacInputSystem* mac_input,
                                    const std::shared_ptr<CallbackHub>& hub) {
  if (mac_input == nullptr || hub == nullptr) {
    return;
  }
  bool has_callback = false;
  {
    std::scoped_lock lock(hub->mutex);
    has_callback = !hub->shutting_down && (hub->guide_callback != nullptr);
  }
  if (!has_callback) {
    mac_input->SetGuideButtonCallback(nullptr);
    return;
  }
  mac_input->SetGuideButtonCallback(
      [hub](std::uint32_t user_index, bool pressed) { hub->InvokeGuide(user_index, pressed); });
}

void InstallGuideCallbackOnEmulator(xello::runtime::Emulator* emu,
                                    const std::shared_ptr<CallbackHub>& hub) {
  InstallGuideCallbackOnMacInput(GetMacInputSystem(emu), hub);
}

struct ActiveMacInputRef {
  std::shared_ptr<xello::runtime::Emulator> emu;
  std::shared_ptr<xello::hid::MacInputSystem> idle_input;
  xello::hid::MacInputSystem* input = nullptr;
};

[[nodiscard]] ActiveMacInputRef AcquireActiveMacInput(const XelloEngine* engine) {
  if (engine == nullptr) {
    return {};
  }
  if (auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (auto* mac_input = GetMacInputSystem(emu.get()); mac_input != nullptr) {
      return ActiveMacInputRef{
          .emu = std::move(emu),
          .idle_input = nullptr,
          .input = mac_input,
      };
    }
  }
  std::shared_ptr<xello::hid::MacInputSystem> idle;
  {
    std::scoped_lock lock(engine->idle_input_mutex);
    const XelloSessionState state = engine->session_state.load(std::memory_order_acquire);
    const bool allow_lazy_idle = (state == XELLO_SESSION_IDLE || state == XELLO_SESSION_FAULTED);
    if (engine->idle_input == nullptr && allow_lazy_idle) {
      auto created = std::make_shared<xello::hid::MacInputSystem>();
      if (created != nullptr && created->Initialize()) {
        bool rumble = true;
        {
          std::scoped_lock meta_lock(engine->meta_mutex);
          rumble = engine->rumble_enabled;
        }
        created->SetRumbleEnabled(rumble);
        InstallGuideCallbackOnMacInput(created.get(), engine->callbacks);
        engine->idle_input = std::move(created);
      }
    }
    idle = engine->idle_input;
  }
  return ActiveMacInputRef{
      .emu = nullptr,
      .idle_input = idle,
      .input = idle.get(),
  };
}

void ShutdownAndReleaseIdleInput(const XelloEngine* engine) {
  if (engine == nullptr) {
    return;
  }
  engine->rumble_pulses.CancelPending();
  std::shared_ptr<xello::hid::MacInputSystem> old_idle;
  {
    std::scoped_lock lock(engine->idle_input_mutex);
    old_idle = std::exchange(engine->idle_input, nullptr);
  }
  if (old_idle != nullptr) {
    old_idle->SetGuideButtonCallback(nullptr);
    old_idle->Shutdown();
    old_idle.reset();
  }
}

struct MainQueueDetachWaitState {
  std::shared_ptr<xello::runtime::Emulator> emu;
  std::mutex mutex;
  std::condition_variable cv;
  bool done = false;
};

struct MainQueueDetachWaitTask {
  std::shared_ptr<MainQueueDetachWaitState> state;
};

void ExecuteMainQueueDetachWaitTask(void* raw_ctx) {
  std::unique_ptr<MainQueueDetachWaitTask> task(static_cast<MainQueueDetachWaitTask*>(raw_ctx));
  if (task == nullptr || task->state == nullptr) {
    return;
  }
  if (task->state->emu != nullptr && task->state->emu->IsInitialized()) {
    task->state->emu->DetachPresentationLayer();
  }
  {
    std::scoped_lock lock(task->state->mutex);
    task->state->done = true;
  }
  task->state->cv.notify_all();
}

// Synchronously shuts down and frees any existing Emulator BEFORE constructing the next Emulator,
// eliminating the >1 GiB dual-UMA RSS spike during title switches and resets (BUG-16).
void ShutdownAndReleaseCurrentEmulator(XelloEngine* engine, bool honor_stop_request) {
  if (engine == nullptr) {
    return;
  }
  engine->rumble_pulses.CancelPending();
  std::shared_ptr<xello::runtime::Emulator> old_emu;
  {
    std::unique_lock emu_lock(engine->emulator_rw_mutex);
    old_emu = std::exchange(engine->emulator, nullptr);
  }
  if (old_emu == nullptr) {
    return;
  }
  old_emu->SetPostProfileAppliedCallback({});
  if (auto* mac_input = GetMacInputSystem(old_emu.get()); mac_input != nullptr) {
    mac_input->SetGuideButtonCallback(nullptr);
  }
  if (auto* m4 =
          dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(old_emu->graphics_system());
      m4 != nullptr) {
    m4->SetFramePresentCallback(nullptr);
  }
  if (old_emu->HasAttachedPresentationLayer() && !IsOnMainThread()) {
    auto wait_state = std::make_shared<MainQueueDetachWaitState>();
    wait_state->emu = old_emu;
    auto* task = new (std::nothrow) MainQueueDetachWaitTask{.state = wait_state};
    if (task != nullptr) {
      ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueDetachWaitTask);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
      std::unique_lock lk(wait_state->mutex);
      while (!wait_state->done) {
        if (honor_stop_request && engine->stop_requested.load(std::memory_order_acquire)) {
          break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
          break;
        }
        (void)wait_state->cv.wait_for(lk, std::chrono::milliseconds(5));
      }
      if (!wait_state->done) {
        lk.unlock();
        ReleaseReplacedEmulatorSafely(std::move(old_emu));
        return;
      }
    } else {
      ReleaseReplacedEmulatorSafely(std::move(old_emu));
      return;
    }
  } else if (old_emu->HasAttachedPresentationLayer()) {
    old_emu->DetachPresentationLayer();
  }
  old_emu->Shutdown();
  old_emu.reset();
}

void InstallFramePresentCallbackOnEmulator(xello::runtime::Emulator* emu,
                                           const std::shared_ptr<FrameTimingHub>& timing) {
  if (emu == nullptr || timing == nullptr) {
    return;
  }
  if (auto* metal4 =
          dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
      metal4 != nullptr) {
    metal4->SetFramePresentCallback(
        [timing](std::uint32_t /*width*/, std::uint32_t /*height*/, std::uint64_t swap_count) {
          timing->Sync(swap_count, 0.0);
        });
  }
}

void ResetStaleProfileCVarsToDefault() {
  auto& reg = xello::base::CVarRegistry::Instance();
  for (const xello::base::CVarSnapshot& snap : reg.ListAll()) {
    if (snap.source != xello::base::CVarSource::kProfileToml) {
      continue;
    }
    switch (snap.type) {
      case xello::base::CVarType::kBool:
        reg.Register<bool>(snap.section, snap.name, std::get<bool>(snap.default_value))
            .ResetToDefault();
        break;
      case xello::base::CVarType::kInt64:
        reg.Register<std::int64_t>(snap.section, snap.name,
                                   std::get<std::int64_t>(snap.default_value))
            .ResetToDefault();
        break;
      case xello::base::CVarType::kUint64:
        reg.Register<std::uint64_t>(snap.section, snap.name,
                                    std::get<std::uint64_t>(snap.default_value))
            .ResetToDefault();
        break;
      case xello::base::CVarType::kDouble:
        reg.Register<double>(snap.section, snap.name, std::get<double>(snap.default_value))
            .ResetToDefault();
        break;
      case xello::base::CVarType::kString:
        reg.Register<std::string>(snap.section, snap.name,
                                  std::get<std::string>(snap.default_value), snap.description)
            .ResetToDefault();
        break;
    }
  }
}

// Re-syncs explicitly configured global CVars prior to launching a title so stale kProfileToml
// values from a previous title never leak into the next title, while leaving untouched settings
// at kDefault so Emulator::Initialize() -> ApplyHostTierDefaults() takes effect cleanly
// (S6-APP-01).
void SyncGlobalCVarsBeforeTitleLaunch(const XelloEngine* engine) {
  xello::gpu::metal4::EdramModeOverride edram = xello::gpu::metal4::EdramModeOverride::kAuto;
  bool edram_cfg = false;
  bool edram_rt = false;
  xello::gpu::metal4::ReadbackMode readback = xello::gpu::metal4::ReadbackMode::kAuto;
  bool readback_cfg = false;
  bool readback_rt = false;
  std::uint32_t license_mask = xello::kernel::xam::default_offline_license_mask;
  bool license_cfg = false;
  bool license_rt = false;
  xello::gpu::metal4::UpscalerMode upscaler = xello::gpu::metal4::UpscalerMode::kSpatial;
  bool upscaler_cfg = false;
  bool upscaler_rt = false;
  bool frame_interp = false;
  bool frame_interp_cfg = false;
  bool frame_interp_rt = false;
  bool neural_optflow = false;
  bool neural_optflow_cfg = false;
  bool neural_optflow_rt = false;
  bool hdr_edr = true;
  bool hdr_edr_cfg = false;
  bool hdr_edr_rt = false;
  std::uint32_t target_fps = 120U;
  bool target_fps_cfg = false;
  bool target_fps_rt = false;
  std::uint32_t res_scale = 1U;
  bool res_scale_cfg = false;
  bool res_scale_rt = false;
  bool audio_muted = false;
  bool audio_muted_cfg = false;
  bool audio_muted_rt = false;
  bool audio_force_stereo = false;
  bool audio_force_stereo_cfg = false;
  bool audio_force_stereo_rt = false;
  bool rumble = true;
  bool rumble_cfg = false;
  bool rumble_rt = false;
  bool aot_enabled = true;
  bool aot_cfg = false;
  bool aot_rt = false;
  bool shader_cache = true;
  bool shader_cache_cfg = false;
  bool shader_cache_rt = false;
  XelloNetworkMode net_mode = XELLO_NETWORK_MODE_OFFLINE;
  bool net_mode_cfg = false;
  bool net_mode_rt = false;
  {
    std::scoped_lock lock(engine->meta_mutex);
    edram = engine->edram_mode;
    edram_cfg = engine->edram_mode_is_configured;
    edram_rt = engine->edram_mode_is_runtime_override;
    readback = engine->readback_mode;
    readback_cfg = engine->readback_mode_is_configured;
    readback_rt = engine->readback_mode_is_runtime_override;
    license_mask = engine->license_mask;
    license_cfg = engine->license_mask_is_configured;
    license_rt = engine->license_mask_is_runtime_override;
    upscaler = engine->upscaler_mode;
    upscaler_cfg = engine->upscaler_mode_is_configured;
    upscaler_rt = engine->upscaler_mode_is_runtime_override;
    frame_interp = engine->frame_interpolation_enabled;
    frame_interp_cfg = engine->frame_interpolation_is_configured;
    frame_interp_rt = engine->frame_interpolation_is_runtime_override;
    neural_optflow = engine->neural_optical_flow_enabled;
    neural_optflow_cfg = engine->neural_optical_flow_is_configured;
    neural_optflow_rt = engine->neural_optical_flow_is_runtime_override;
    hdr_edr = engine->hdr_edr_enabled;
    hdr_edr_cfg = engine->hdr_edr_is_configured;
    hdr_edr_rt = engine->hdr_edr_is_runtime_override;
    target_fps = engine->target_fps;
    target_fps_cfg = engine->target_fps_is_configured;
    target_fps_rt = engine->target_fps_is_runtime_override;
    res_scale = engine->resolution_scale;
    res_scale_cfg = engine->resolution_scale_is_configured;
    res_scale_rt = engine->resolution_scale_is_runtime_override;
    audio_muted = engine->audio_muted;
    audio_muted_cfg = engine->audio_muted_is_configured;
    audio_muted_rt = engine->audio_muted_is_runtime_override;
    audio_force_stereo = engine->audio_force_stereo;
    audio_force_stereo_cfg = engine->audio_force_stereo_is_configured;
    audio_force_stereo_rt = engine->audio_force_stereo_is_runtime_override;
    rumble = engine->rumble_enabled;
    rumble_cfg = engine->rumble_is_configured;
    rumble_rt = engine->rumble_is_runtime_override;
    aot_enabled = engine->aot_cache_enabled;
    aot_cfg = engine->aot_cache_is_configured;
    aot_rt = engine->aot_cache_is_runtime_override;
    shader_cache = engine->shader_cache_enabled;
    shader_cache_cfg = engine->shader_cache_is_configured;
    shader_cache_rt = engine->shader_cache_is_runtime_override;
    net_mode = engine->network_mode;
    net_mode_cfg = engine->network_mode_is_configured;
    net_mode_rt = engine->network_mode_is_runtime_override;
  }

  EnsureBridgeAndCoreCVarsRegistered();
  ResetStaleProfileCVarsToDefault();

  const auto src_for = [](bool is_rt) noexcept -> xello::base::CVarSource {
    return is_rt ? xello::base::CVarSource::kRuntimeOverride : xello::base::CVarSource::kGlobalToml;
  };

  if (edram_cfg || edram_rt) {
    (void)SetBridgeCVar<std::string>("gpu", "edram_mode", "auto",
                                     std::string(xello::gpu::metal4::EdramModeOverrideName(edram)),
                                     src_for(edram_rt));
  }
  if (readback_cfg || readback_rt) {
    (void)SetBridgeCVar<std::string>("gpu", "readback_mode", "auto",
                                     std::string(xello::gpu::metal4::ReadbackModeName(readback)),
                                     src_for(readback_rt));
  }
  if (license_cfg || license_rt) {
    (void)SetBridgeCVar<std::int64_t>(
        "xam", "license_mask", -1,
        static_cast<std::int64_t>(static_cast<std::int32_t>(license_mask)), src_for(license_rt));
  }
  if (upscaler_cfg || upscaler_rt) {
    (void)SetBridgeCVar<std::string>("gpu", "upscaler", "spatial",
                                     std::string(xello::gpu::metal4::UpscalerModeName(upscaler)),
                                     src_for(upscaler_rt));
  }
  if (frame_interp_cfg || frame_interp_rt) {
    (void)SetBridgeCVar<bool>("gpu", "frame_interpolation", false, frame_interp,
                              src_for(frame_interp_rt));
  }
  if (neural_optflow_cfg || neural_optflow_rt) {
    (void)SetBridgeCVar<bool>("gpu", "neural_optical_flow", false, neural_optflow,
                              src_for(neural_optflow_rt));
  }
  if (hdr_edr_cfg || hdr_edr_rt) {
    (void)SetBridgeCVar<bool>("gpu", "hdr_edr", true, hdr_edr, src_for(hdr_edr_rt));
  }
  if (target_fps_cfg || target_fps_rt) {
    (void)SetBridgeCVar<std::int64_t>(
        "gpu", "target_fps", 120, static_cast<std::int64_t>(target_fps), src_for(target_fps_rt));
  }
  if (res_scale_cfg || res_scale_rt) {
    (void)SetBridgeCVar<std::int64_t>("gpu", "resolution_scale", 1,
                                      static_cast<std::int64_t>(res_scale), src_for(res_scale_rt));
  }
  if (audio_muted_cfg || audio_muted_rt) {
    (void)SetBridgeCVar<bool>("apu", "mute", false, audio_muted, src_for(audio_muted_rt));
  }
  if (audio_force_stereo_cfg || audio_force_stereo_rt) {
    (void)SetBridgeCVar<bool>("apu", "force_stereo", false, audio_force_stereo,
                              src_for(audio_force_stereo_rt));
  }
  if (rumble_cfg || rumble_rt) {
    (void)SetBridgeCVar<bool>("hid", "rumble", true, rumble, src_for(rumble_rt));
  }
  if (aot_cfg || aot_rt) {
    (void)SetBridgeCVar<bool>("cpu", "aot_enabled", true, aot_enabled, src_for(aot_rt));
  }
  if (shader_cache_cfg || shader_cache_rt) {
    (void)SetBridgeCVar<bool>("gpu", "shader_cache_enabled", true, shader_cache,
                              src_for(shader_cache_rt));
  }
  if (net_mode_cfg || net_mode_rt) {
    const std::string mode_str =
        (net_mode == XELLO_NETWORK_MODE_SYSTEM_LINK) ? "system_link" : "offline";
    (void)SetBridgeCVar<std::string>("net", "mode", std::string("offline"), mode_str,
                                     src_for(net_mode_rt));
  }
}

// Applies non-AppKit / non-CoreAnimation preferences onto a freshly initialized Emulator BEFORE it
// is published to readers or attached to a CAMetalLayer (CRIT-1, CRIT-3, CRIT-4).
void ApplyNonLayerPreferencesToEmulator(const XelloEngine* engine, xello::runtime::Emulator* emu) {
  if (engine == nullptr || emu == nullptr || !emu->IsInitialized()) {
    return;
  }
  xello::gpu::metal4::UpscalerMode upscaler = xello::gpu::metal4::UpscalerMode::kSpatial;
  bool upscaler_rt = false;
  xello::gpu::metal4::ReadbackMode readback = xello::gpu::metal4::ReadbackMode::kAuto;
  bool readback_rt = false;
  bool license_rt = false;
  std::uint32_t license_mask = xello::kernel::xam::default_offline_license_mask;
  bool frame_interp = false;
  bool frame_interp_rt = false;
  bool neural_optflow = false;
  bool neural_optflow_rt = false;
  std::uint32_t target_fps = 120U;
  bool target_fps_rt = false;
  std::uint32_t res_scale = 1U;
  bool res_scale_rt = false;
  bool muted = false;
  bool muted_rt = false;
  bool force_stereo = false;
  bool force_stereo_rt = false;
  bool rumble = true;
  bool rumble_rt = false;
  fs::path trace_path;
  {
    std::scoped_lock lock(engine->meta_mutex);
    upscaler = engine->upscaler_mode;
    upscaler_rt = engine->upscaler_mode_is_runtime_override;
    readback = engine->readback_mode;
    readback_rt = engine->readback_mode_is_runtime_override;
    license_rt = engine->license_mask_is_runtime_override;
    license_mask = engine->license_mask;
    frame_interp = engine->frame_interpolation_enabled;
    frame_interp_rt = engine->frame_interpolation_is_runtime_override;
    neural_optflow = engine->neural_optical_flow_enabled;
    neural_optflow_rt = engine->neural_optical_flow_is_runtime_override;
    target_fps = engine->target_fps;
    target_fps_rt = engine->target_fps_is_runtime_override;
    res_scale = engine->resolution_scale;
    res_scale_rt = engine->resolution_scale_is_runtime_override;
    muted = engine->audio_muted;
    muted_rt = engine->audio_muted_is_runtime_override;
    force_stereo = engine->audio_force_stereo;
    force_stereo_rt = engine->audio_force_stereo_is_runtime_override;
    rumble = engine->rumble_enabled;
    rumble_rt = engine->rumble_is_runtime_override;
    trace_path = engine->pending_gpu_trace_path;
  }

  const auto& cvars = xello::base::CVarRegistry::Instance();
  const xello::gpu::metal4::MetalFxCVarSettings fx_cvars =
      xello::gpu::metal4::GetMetalFxCVarSettings();
  const xello::gpu::metal4::UpscalerMode eff_upscaler =
      upscaler_rt ? upscaler : xello::gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
  const bool eff_frame_interp = frame_interp_rt ? frame_interp : fx_cvars.frame_interpolation;
  const bool eff_neural_optflow = neural_optflow_rt ? neural_optflow : QueryNeuralOpticalFlowCVar();
  const std::uint32_t eff_target_fps =
      target_fps_rt
          ? target_fps
          : ((fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps));
  const std::uint32_t eff_res_scale = res_scale_rt ? res_scale : QueryResolutionScaleCVar();
  const bool eff_muted = muted_rt ? muted : cvars.Get<bool>("apu.mute").value_or(muted);
  const bool eff_stereo =
      force_stereo_rt ? force_stereo : cvars.Get<bool>("apu.force_stereo").value_or(force_stereo);
  const bool eff_rumble = rumble_rt ? rumble : cvars.Get<bool>("hid.rumble").value_or(rumble);

  emu->SetUpscalerMode(eff_upscaler);
  emu->SetFrameInterpolationEnabled(eff_frame_interp);
  ForwardNeuralOpticalFlow(emu, eff_neural_optflow);
  // Safe off-main because emu has no CAMetalLayer attached yet.
  emu->SetTargetFps(eff_target_fps);
  ForwardResolutionScale(emu, eff_res_scale);

  if (auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
      m4 != nullptr) {
    if (readback_rt) {
      m4->SetReadbackMode(readback);
    }
    if (!trace_path.empty()) {
      m4->ConfigureFrameCapture(1U, trace_path);
    }
  }

  if (license_rt) {
    if (xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
      if (xello::kernel::xam::XamState* xam = xello::kernel::xam::FindXamState(*ks);
          xam != nullptr) {
        xam->content_manager().SetLicenseMask(license_mask);
      }
    }
  }

  if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
    apu->SetMuted(eff_muted);
    apu->SetForceStereo(eff_stereo);
  }
  if (auto* mac_input = GetMacInputSystem(emu); mac_input != nullptr) {
    mac_input->SetRumbleEnabled(eff_rumble);
  }
  InstallGuideCallbackOnEmulator(emu, engine->callbacks);
  InstallFramePresentCallbackOnEmulator(emu, engine->frame_timing);
}

void ScheduleMainThreadLayerAttachIfPresent(XelloEngine* engine,
                                            const std::shared_ptr<xello::runtime::Emulator>& emu) {
  void* retained_copy = nullptr;
  {
    std::scoped_lock lock(engine->layer_gate->mutex);
    if (!engine->layer_gate->shutting_down && engine->layer_gate->retained_layer != nullptr) {
      retained_copy = engine->layer_gate->retained_layer;
      ::CFRetain(static_cast<CFTypeRef>(retained_copy));
    }
  }
  if (retained_copy == nullptr) {
    return;
  }
  bool hdr_edr = true;
  bool hdr_edr_rt = false;
  std::uint32_t target_fps = 120U;
  bool target_fps_rt = false;
  {
    std::scoped_lock lock(engine->meta_mutex);
    hdr_edr = engine->hdr_edr_enabled;
    hdr_edr_rt = engine->hdr_edr_is_runtime_override;
    target_fps = engine->target_fps;
    target_fps_rt = engine->target_fps_is_runtime_override;
  }

  if (IsOnMainThread()) {
    ApplyEffectiveLayerPresentationSettings(emu.get(), hdr_edr, hdr_edr_rt, target_fps,
                                            target_fps_rt);
    (void)emu->AttachPresentationLayer(retained_copy);
    ::CFRelease(static_cast<CFTypeRef>(retained_copy));
    return;
  }

  auto* task = new (std::nothrow) MainQueueAttachTask{
      .weak_emu = emu,
      .gate = engine->layer_gate,
      .retained_layer = retained_copy,
      .hdr_edr = hdr_edr,
      .hdr_edr_is_runtime_override = hdr_edr_rt,
      .target_fps = target_fps,
      .target_fps_is_runtime_override = target_fps_rt,
  };
  if (task == nullptr) {
    ::CFRelease(static_cast<CFTypeRef>(retained_copy));
    return;
  }
  ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueAttachTask);
}

void ResumePausedResources(XelloEngine* engine,
                           const std::shared_ptr<xello::runtime::Emulator>& emu) {
  std::scoped_lock pause_lock(engine->pause_mutex);
  if (!engine->is_paused) {
    return;
  }
  xello::base::SetGuestClockPaused(false);
  if (emu != nullptr && emu->IsInitialized()) {
    SetDisplayLinkPausedThreadSafe(emu, false);
    if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
      bool user_muted = false;
      {
        std::scoped_lock meta_lock(engine->meta_mutex);
        user_muted = engine->audio_muted;
      }
      apu->SetMuted(user_muted);
    }
    if (xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
      for (const std::uint32_t tid : engine->suspended_thread_ids) {
        if (auto thread = ks->GetThreadById(tid); thread) {
          (void)thread->Resume();
        }
      }
    }
  }
  engine->suspended_thread_ids.clear();
  engine->is_paused = false;
}

[[nodiscard]] std::string FindPrimaryXexVfsPath(const xello::vfs::VirtualFileSystem& vfs,
                                                const xello::vfs::VfsDevice* device) {
  if (vfs.ResolvePath(R"(game:\default.xex)") != nullptr) {
    return R"(game:\default.xex)";
  }
  if (device == nullptr || device->root_entry() == nullptr) {
    return {};
  }
  for (const auto& child : device->root_entry()->children()) {
    if (!child->is_directory()) {
      const std::string lower = ToLowerAscii(child->name());
      if (lower.ends_with(".xex")) {
        return "game:\\" + child->name();
      }
    }
  }
  return {};
}

[[nodiscard]] std::uint64_t ComputePathSizeReadOnly(const fs::path& path) noexcept {
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {
    const auto sz = fs::file_size(path, ec);
    return ec ? 0ULL : static_cast<std::uint64_t>(sz);
  }
  if (!fs::is_directory(path, ec)) {
    return 0ULL;
  }
  std::uint64_t total = 0ULL;
  std::size_t visited = 0U;
  for (const auto& entry :
       fs::recursive_directory_iterator(path, fs::directory_options::skip_permission_denied, ec)) {
    if (ec || visited >= 4096U) {
      break;
    }
    ++visited;
    if (entry.is_regular_file(ec) && !ec) {
      const auto sz = entry.file_size(ec);
      if (!ec) {
        total += static_cast<std::uint64_t>(sz);
      }
    }
  }
  return total;
}

[[nodiscard]] std::string ExtractEngineFamilyFromProfile(const fs::path& profile_path) {
  try {
    const toml::table root = toml::parse_file(profile_path.string());
    if (const auto* engine_tbl = root["engine"].as_table()) {
      if (const auto* fam = engine_tbl->get("family")) {
        if (const auto* sval = fam->as_string()) {
          return sval->get();
        }
      }
    }
  } catch (...) {
    return {};
  }
  return {};
}

[[nodiscard]] int32_t InspectGamePackageInternal(const fs::path& pkg_path,
                                                 const fs::path& primary_profiles_dir,
                                                 const fs::path& fallback_profiles_dir,
                                                 XelloGameMetadata* out_meta,
                                                 std::string* out_error,
                                                 std::string_view xex_relative_path = {}) {
  std::memset(out_meta, 0, sizeof(*out_meta));
  CopyCStringBounded(out_meta->default_edram_mode, sizeof(out_meta->default_edram_mode), "auto");

  std::error_code ec;
  if (!fs::exists(pkg_path, ec)) {
    if (out_error != nullptr) {
      *out_error = "path_not_found";
    }
    return -1;
  }

  std::uint64_t file_size_bytes = ComputePathSizeReadOnly(pkg_path);
  std::string package_format;
  std::string fallback_title_name;
  std::uint32_t fallback_title_id = 0U;
  std::uint32_t fallback_media_id = 0U;

  xello::kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations();

  xello::kernel::XexModule xex_mod;
  xello::kernel::XexLoadResult load_res{};

  const std::string normalized_rel = NormalizeRelativeXexPath(xex_relative_path);
  const bool is_direct_xex =
      fs::is_regular_file(pkg_path, ec) && ToLowerAscii(pkg_path.extension().string()) == ".xex";

  if (is_direct_xex) {
    if (!normalized_rel.empty() &&
        ToLowerAscii(normalized_rel) != ToLowerAscii(pkg_path.filename().string())) {
      if (out_error != nullptr) {
        *out_error = "xex_not_found";
      }
      return -1;
    }
    package_format = "xex2";
    load_res = xex_mod.LoadFromHostFile(pkg_path, /*memory=*/nullptr, key_ring);
  } else {
    xello::vfs::VirtualFileSystem local_vfs;
    const xello::vfs::AutoMountResult mount =
        local_vfs.AutoMountPackage(pkg_path, xello::vfs::kCdromDevicePath,
                                   /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      if (out_error != nullptr) {
        *out_error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      }
      return -1;
    }
    package_format = !mount.format_name.empty() ? mount.format_name
                                                : std::string(xello::vfs::ToString(mount.format));

    if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device);
        stfs != nullptr) {
      fallback_title_id = stfs->header_info().title_id;
      fallback_media_id = stfs->header_info().media_id;
      fallback_title_name = stfs->header_info().display_name;
    } else if (const auto* svod =
                   dynamic_cast<const xello::vfs::XContentContainerDevice*>(mount.device);
               svod != nullptr) {
      fallback_title_id = svod->header_info().title_id;
      fallback_title_name = svod->header_info().display_name;
      file_size_bytes += svod->header_info().data_file_combined_size;
    }

    std::string xex_vfs_path;
    if (!normalized_rel.empty()) {
      xex_vfs_path = BuildGameVfsPath(normalized_rel);
      const xello::vfs::VfsEntry* target_entry = local_vfs.ResolvePath(xex_vfs_path);
      if (target_entry == nullptr || target_entry->is_directory()) {
        if (out_error != nullptr) {
          *out_error = "xex_not_found";
        }
        return -1;
      }
    } else {
      xex_vfs_path = FindPrimaryXexVfsPath(local_vfs, mount.device);
      if (xex_vfs_path.empty()) {
        if (out_error != nullptr) {
          *out_error = "no_primary_xex_found";
        }
        return -1;
      }
    }
    load_res = xex_mod.LoadFromVfs(xex_vfs_path, local_vfs, /*memory=*/nullptr, key_ring);
  }

  if (!load_res.headers_parsed) {
    if (out_error != nullptr) {
      *out_error = "xex_parse_failed:" + std::string(xello::kernel::ToString(load_res.status));
    }
    return -1;
  }

  const std::uint32_t title_id =
      (xex_mod.title_id() != 0U) ? xex_mod.title_id() : fallback_title_id;
  const std::uint32_t media_id =
      (xex_mod.media_id() != 0U) ? xex_mod.media_id() : fallback_media_id;
  const std::uint32_t disc_number =
      xex_mod.headers().execution_info.has_value()
          ? static_cast<std::uint32_t>(xex_mod.headers().execution_info->disc_number)
          : 0U;

  std::string title_name = fallback_title_name;
  std::string engine_family;
  std::string default_edram_mode = "auto";
  bool has_profile = false;

  const auto try_apply_profile_dir = [&](const fs::path& dir) {
    if (has_profile || dir.empty() || title_id == 0U) {
      return;
    }
    const xello::runtime::TitleProfileLoadResult prof =
        xello::runtime::TitleProfile::LoadForTitle(dir, title_id);
    if (prof.ok) {
      has_profile = true;
      if (!prof.profile.title_name.empty()) {
        title_name = prof.profile.title_name;
      }
      engine_family = ExtractEngineFamilyFromProfile(prof.profile.source_path);
      if (const xello::base::CVarValue* mode_val = prof.profile.FindCVar("gpu.edram_mode");
          mode_val != nullptr && std::holds_alternative<std::string>(*mode_val)) {
        default_edram_mode = std::get<std::string>(*mode_val);
      }
    }
  };
  try_apply_profile_dir(primary_profiles_dir);
  try_apply_profile_dir(fallback_profiles_dir);

  if (title_name.empty()) {
    title_name =
        fs::is_directory(pkg_path, ec) ? pkg_path.filename().string() : pkg_path.stem().string();
    if (title_name.empty() && !xex_mod.headers().original_pe_name.empty()) {
      title_name = xex_mod.headers().original_pe_name;
    }
  }

  out_meta->title_id = title_id;
  out_meta->media_id = media_id;
  out_meta->pdata_function_count = static_cast<std::uint32_t>(xex_mod.pdata_functions().size());
  out_meta->disc_number = disc_number;
  out_meta->file_size_bytes = file_size_bytes;
  out_meta->valid = 1U;
  out_meta->has_profile = has_profile ? 1U : 0U;
  CopyCStringBounded(out_meta->package_format, sizeof(out_meta->package_format), package_format);
  CopyCStringBounded(out_meta->title_name, sizeof(out_meta->title_name), title_name);
  CopyCStringBounded(out_meta->engine_family, sizeof(out_meta->engine_family), engine_family);
  CopyCStringBounded(out_meta->default_edram_mode, sizeof(out_meta->default_edram_mode),
                     default_edram_mode);
  return 0;
}

// Stops any active session while holding lifecycle_mutex, collecting state transitions so caller
// delivers callbacks strictly AFTER releasing lifecycle_mutex (HIGH-4).
void StopActiveSessionLocked(XelloEngine* engine,
                             std::vector<XelloSessionState>* pending_notifications) {
  engine->stop_requested.store(true, std::memory_order_release);

  {
    std::scoped_lock state_lock(engine->state_mutex);
    const XelloSessionState cur = engine->session_state.load(std::memory_order_acquire);
    if (cur == XELLO_SESSION_LOADING || cur == XELLO_SESSION_RUNNING ||
        cur == XELLO_SESSION_PAUSED) {
      engine->session_state.store(XELLO_SESSION_STOPPING, std::memory_order_release);
      if (pending_notifications != nullptr) {
        pending_notifications->push_back(XELLO_SESSION_STOPPING);
      }
    }
  }

  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    ResumePausedResources(engine, emu);
    if (emu->kernel_state() != nullptr) {
      emu->kernel_state()->RequestTitleTermination(0U);
    }
  } else {
    ResumePausedResources(engine, nullptr);
  }

  if (engine->session_thread.joinable()) {
    engine->session_thread.join();
  }

  xello::base::SetGuestClockPaused(false);
  engine->stop_requested.store(false, std::memory_order_release);
  if (RecordStateTransitionLocked(engine, XELLO_SESSION_IDLE) && pending_notifications != nullptr) {
    pending_notifications->push_back(XELLO_SESSION_IDLE);
  }
}

void RunTitleSession(XelloEngine* engine) {
  fs::path title_path;
  std::string xex_relative_path;
  fs::path profiles_dir;
  fs::path patches_dir;
  fs::path patch_overrides_dir;
  {
    std::scoped_lock lock(engine->meta_mutex);
    title_path = engine->last_title_path;
    xex_relative_path = engine->last_xex_relative_path;
    profiles_dir = engine->last_profiles_dir;
    patches_dir = engine->last_patches_dir;
    patch_overrides_dir = engine->patch_overrides_dir;
  }

  XelloGameMetadata meta{};
  std::string inspect_err;
  if (InspectGamePackageInternal(title_path, profiles_dir, {}, &meta, &inspect_err,
                                 xex_relative_path) != 0) {
    {
      std::scoped_lock lock(engine->meta_mutex);
      engine->last_error = inspect_err;
    }
    TransitionSessionState(engine, XELLO_SESSION_FAULTED);
    return;
  }

  {
    std::scoped_lock lock(engine->meta_mutex);
    engine->active_title_id = meta.title_id;
    engine->active_media_id = meta.media_id;
    engine->active_title_name = meta.title_name;
    engine->last_error.clear();
  }

  if (engine->stop_requested.load(std::memory_order_acquire)) {
    TransitionSessionState(engine, XELLO_SESSION_IDLE);
    return;
  }

  // BUG-16: Shut down any idle HID helper (preventing duplicate Guide callbacks) AND destroy the
  // previous Emulator's 512 MiB UMA + MAP_JIT + Metal + AUHAL BEFORE allocating next_emu,
  // eliminating the >1 GiB dual-UMA RSS spike on title switches and warm resets!
  ShutdownAndReleaseIdleInput(engine);
  ShutdownAndReleaseCurrentEmulator(engine, /*honor_stop_request=*/true);

  if (engine->stop_requested.load(std::memory_order_acquire)) {
    TransitionSessionState(engine, XELLO_SESSION_IDLE);
    return;
  }

  // Sync global CVar defaults before initializing next Emulator so per-title profiles apply
  // cleanly on top of global config (CRIT-4) and Metal4 picks up hdr_edr/upscaler without
  // off-main AppKit mutations (CRIT-3).
  SyncGlobalCVarsBeforeTitleLaunch(engine);

  // CRIT-1: Build & initialize the new Emulator completely OFF-LOCK so @MainActor telemetry,
  // input, and layer calls NEVER stall during 512 MiB UMA + Metal 4 + AUHAL initialization!
  auto next_emu = std::make_shared<xello::runtime::Emulator>();
  xello::runtime::EmulatorConfig cfg{};
  cfg.gpu_backend = xello::runtime::GpuBackendKind::kMetal4;
  cfg.audio_backend = xello::runtime::AudioBackendKind::kAuhal;
  cfg.input_backend = xello::runtime::InputBackendKind::kGameController;
  const xello::net::NetworkCVarSettings net_settings = xello::net::GetNetworkCVarSettings();
  cfg.network_backend =
      (xello::net::ParseNetworkMode(net_settings.mode) != xello::net::NetworkMode::kOffline)
          ? xello::runtime::NetworkBackendKind::kMac
          : xello::runtime::NetworkBackendKind::kNull;
  cfg.profiles_dir = std::move(profiles_dir);
  cfg.patches_dir = std::move(patches_dir);
  cfg.patch_overrides_dir = patch_overrides_dir;
  cfg.enable_vblank_thread = true;
  cfg.enable_audio_pump = true;
  // Let cpu.aot_enabled CVar (HostTierDefault, GlobalToml, TitleProfile, or RuntimeOverride)
  // govern Tier-2 AOT enablement in both directions (S6-APP-01).
  cfg.enable_aot_cache = true;

  if (!next_emu->Initialize(cfg)) {
    {
      std::scoped_lock meta_lock(engine->meta_mutex);
      engine->last_error = "emulator_initialize_failed";
    }
    TransitionSessionState(engine, XELLO_SESSION_FAULTED);
    return;
  }

  // Apply per-title user patch toggle overrides BEFORE LaunchTitle / ApplyPatchesForTitle.
  if (!patch_overrides_dir.empty()) {
    (void)next_emu->patcher().ApplyUserOverrides(patch_overrides_dir);
  }

  if (engine->stop_requested.load(std::memory_order_acquire)) {
    next_emu->Shutdown();
    TransitionSessionState(engine, XELLO_SESSION_IDLE);
    return;
  }

  ApplyNonLayerPreferencesToEmulator(engine, next_emu.get());
  const std::uint64_t pre_compiled = (next_emu->a64_backend() != nullptr)
                                         ? next_emu->a64_backend()->stats().functions_compiled
                                         : 0ULL;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->pre_launch_compiled_functions = pre_compiled;
  }

  // S6-APP-02: Defer CAMetalLayer attachment until AFTER TitleProfile CVars have applied inside
  // ExecuteLoadedTitle(), eliminating pre-profile layer races and off-main dispatch_sync stalls.
  {
    std::scoped_lock gate_lock(engine->layer_gate->mutex);
    engine->layer_gate->profile_ready = false;
  }
  const std::weak_ptr<xello::runtime::Emulator> weak_next_emu = next_emu;
  next_emu->SetPostProfileAppliedCallback([engine, weak_next_emu]() {
    {
      std::scoped_lock gate_lock(engine->layer_gate->mutex);
      engine->layer_gate->profile_ready = true;
    }
    if (engine->stop_requested.load(std::memory_order_acquire)) {
      return;
    }
    if (auto live_emu = weak_next_emu.lock(); live_emu != nullptr && live_emu->IsInitialized()) {
      ScheduleMainThreadLayerAttachIfPresent(engine, live_emu);
    }
  });

  // Publish the freshly initialized Emulator under a microsecond unique_lock.
  {
    std::unique_lock emu_lock(engine->emulator_rw_mutex);
    engine->emulator = next_emu;
  }

  engine->frame_timing->Reset();

  if (engine->stop_requested.load(std::memory_order_acquire)) {
    next_emu->SetPostProfileAppliedCallback({});
    {
      std::scoped_lock gate_lock(engine->layer_gate->mutex);
      engine->layer_gate->profile_ready = true;
    }
    TransitionSessionState(engine, XELLO_SESSION_IDLE);
    return;
  }

  // BUG-16: Transition LOADING -> RUNNING strictly AFTER LaunchTitle/LaunchXexBuffer creates and
  // registers the guest main_thread in KernelState (fixing the early Pause race where Pause fired
  // before any guest XThread existed to suspend!).
  std::mutex watch_mutex;
  std::condition_variable watch_cv;
  bool launch_finished = false;
  std::thread running_watcher([engine, next_emu, &watch_mutex, &watch_cv, &launch_finished]() {
    auto* ks = next_emu->kernel_state();
    while (true) {
      if (engine->stop_requested.load(std::memory_order_acquire)) {
        break;
      }
      if (ks != nullptr && ks->total_threads_created() > 0U) {
        if (RecordStateTransitionLocked(engine, XELLO_SESSION_RUNNING, XELLO_SESSION_LOADING,
                                        /*require_not_stopping=*/true)) {
          engine->callbacks->InvokeState(XELLO_SESSION_RUNNING);
        }
        break;
      }
      std::unique_lock lock(watch_mutex);
      if (watch_cv.wait_for(lock, std::chrono::milliseconds(1),
                            [&launch_finished]() { return launch_finished; })) {
        break;
      }
    }
  });

  xello::runtime::BootReport report{};
  {
    std::error_code ec;
    const bool is_direct_xex = fs::is_regular_file(title_path, ec) &&
                               ToLowerAscii(title_path.extension().string()) == ".xex";
    if (!xex_relative_path.empty() && !is_direct_xex) {
      const xello::vfs::AutoMountResult mount = next_emu->vfs()->AutoMountPackage(
          title_path, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
      if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
        report.stop_reason = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      } else {
        std::vector<std::byte> xex_bytes;
        const std::string vfs_path = BuildGameVfsPath(xex_relative_path);
        const xello::vfs::VfsStatus read_status =
            next_emu->vfs()->ReadFileAll(vfs_path, &xex_bytes);
        if (read_status != xello::vfs::VfsStatus::kSuccess || xex_bytes.empty()) {
          report.stop_reason = "xex_read_failed:" + std::string(xello::vfs::ToString(read_status));
        } else {
          std::string module_name = xex_relative_path;
          std::ranges::replace(module_name, '/', '\\');
          report = next_emu->LaunchXexBuffer(module_name, xex_bytes, /*run_timeout_ms=*/0U);
        }
      }
    } else {
      report = next_emu->LaunchTitle(title_path, /*run_timeout_ms=*/0U);
    }
  }

  {
    std::scoped_lock lock(watch_mutex);
    launch_finished = true;
  }
  watch_cv.notify_all();
  if (running_watcher.joinable()) {
    running_watcher.join();
  }

  next_emu->SetPostProfileAppliedCallback({});
  {
    std::scoped_lock gate_lock(engine->layer_gate->mutex);
    engine->layer_gate->profile_ready = true;
  }

  ResumePausedResources(engine, next_emu);

  // If a fast-exiting valid title spawned and completed main_thread faster than the 1 ms watcher
  // poll, still surface the LOADING -> RUNNING milestone before transitioning to IDLE.
  if (report.threads_created > 0U &&
      RecordStateTransitionLocked(engine, XELLO_SESSION_RUNNING, XELLO_SESSION_LOADING,
                                  /*require_not_stopping=*/true)) {
    engine->callbacks->InvokeState(XELLO_SESSION_RUNNING);
  }

  {
    std::scoped_lock lock(engine->meta_mutex);
    engine->last_compiled_functions = report.compiled_functions;
    engine->last_hle_calls_total = report.hle_calls_total;
    if (!engine->stop_requested.load(std::memory_order_acquire) && (!report.ok || report.crashed)) {
      engine->last_error = report.stop_reason;
    }
  }

  const bool faulted =
      !engine->stop_requested.load(std::memory_order_acquire) && (!report.ok || report.crashed);
  TransitionSessionState(engine, faulted ? XELLO_SESSION_FAULTED : XELLO_SESSION_IDLE);
}

[[nodiscard]] int32_t StartTitleSessionLocked(
    XelloEngine* engine, const fs::path& title_path, std::string_view xex_relative_path,
    const fs::path& profiles_dir, const fs::path& patches_dir,
    std::vector<XelloSessionState>* pending_notifications) {
  std::error_code ec;
  if (title_path.empty() || !fs::exists(title_path, ec)) {
    std::scoped_lock lock(engine->meta_mutex);
    engine->last_error = "path_not_found";
    return -1;
  }

  const std::string normalized_xex = NormalizeRelativeXexPath(xex_relative_path);
  if (!xex_relative_path.empty() && normalized_xex.empty()) {
    bool has_non_space = false;
    for (const char ch : xex_relative_path) {
      if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
        has_non_space = true;
        break;
      }
    }
    if (has_non_space) {
      std::scoped_lock lock(engine->meta_mutex);
      engine->last_error = "invalid_xex_path";
      return -1;
    }
  }

  StopActiveSessionLocked(engine, pending_notifications);

  {
    std::scoped_lock lock(engine->meta_mutex);
    engine->last_title_path = title_path.string();
    engine->last_xex_relative_path = normalized_xex;
    engine->last_profiles_dir = profiles_dir.string();
    engine->last_patches_dir = patches_dir.string();
    engine->active_title_id = 0U;
    engine->active_media_id = 0U;
    engine->active_title_name.clear();
    engine->last_error.clear();
    engine->last_compiled_functions = 0U;
    engine->last_hle_calls_total = 0U;
  }

  engine->frame_timing->Reset();
  engine->stop_requested.store(false, std::memory_order_release);
  if (RecordStateTransitionLocked(engine, XELLO_SESSION_LOADING) &&
      pending_notifications != nullptr) {
    pending_notifications->push_back(XELLO_SESSION_LOADING);
  }

  engine->session_thread = xello::base::SpawnThread(
      xello::base::ThreadRole::kGuestCpu, "xello-session", [engine]() { RunTitleSession(engine); });
  return 0;
}

void RemoveMatchingCacheFiles(const fs::path& dir, std::string_view extension) {
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) {
    return;
  }
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) {
      break;
    }
    if (!entry.is_regular_file(ec) || ec) {
      continue;
    }
    const std::string fname = entry.path().filename().string();
    const bool matches_ext = entry.path().extension() == extension;
    const bool matches_tmp = fname.find(std::string(extension) + ".tmp") != std::string::npos;
    if (matches_ext || matches_tmp) {
      (void)fs::remove(entry.path(), ec);
    }
  }
}

[[nodiscard]] bool TryReadGuestFrontbufferRgba8(const xello::runtime::Emulator& emu,
                                                xello::runtime::RgbaImage* out_image) {
  if (out_image == nullptr || emu.graphics_system() == nullptr || emu.memory() == nullptr) {
    return false;
  }
  const xello::gpu::SwapEventInfo swap = emu.graphics_system()->LastSwapInfo();
  if (swap.frontbuffer_ptr == 0U || swap.frontbuffer_width == 0U || swap.frontbuffer_height == 0U ||
      swap.frontbuffer_width > 4096U || swap.frontbuffer_height > 4096U) {
    return false;
  }
  const std::size_t byte_count = static_cast<std::size_t>(swap.frontbuffer_width) *
                                 static_cast<std::size_t>(swap.frontbuffer_height) * 4U;
  const std::uint32_t phys = swap.frontbuffer_ptr & xello::memory::physical_address_mask;
  if (static_cast<std::uint64_t>(phys) + byte_count > xello::memory::physical_ram_size) {
    return false;
  }
  const std::uint8_t* raw = emu.memory()->TranslatePhysical(phys);
  if (raw == nullptr) {
    return false;
  }
  out_image->width = swap.frontbuffer_width;
  out_image->height = swap.frontbuffer_height;
  out_image->rgba.assign(raw, raw + byte_count);
  return true;
}

}  // namespace

extern "C" {

const char* xello_version_string(void) {
  return xello::base::VersionString();
}

const char* xello_build_config_string(void) {
  return xello::base::BuildConfigString();
}

uint32_t xello_module_count(void) {
  return static_cast<uint32_t>(xello::runtime::Emulator::LinkedModuleCount() + 1U);
}

int32_t xello_query_host_telemetry(XelloHostTelemetry* out_telemetry) {
  if (out_telemetry == nullptr) {
    return -1;
  }

  const xello::base::HostTelemetry host = xello::base::QueryHostTelemetry();
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));

  out_telemetry->page_size_bytes = host.page_size_bytes;
  out_telemetry->cache_line_bytes = host.cache_line_bytes;
  out_telemetry->perf_level_count = host.perf_level_count;
  out_telemetry->physical_cpu_count = host.physical_cpu_count;
  out_telemetry->memory_size_bytes = host.memory_size_bytes;
  out_telemetry->has_feat_lse = host.has_feat_lse ? 1U : 0U;
  out_telemetry->has_feat_lse2 = host.has_feat_lse2 ? 1U : 0U;
  out_telemetry->has_feat_crc32 = host.has_feat_crc32 ? 1U : 0U;
  out_telemetry->has_feat_frintts = host.has_feat_frintts ? 1U : 0U;
  out_telemetry->has_feat_afp = host.has_feat_afp ? 1U : 0U;
  out_telemetry->has_feat_cssc = host.has_feat_cssc ? 1U : 0U;
  out_telemetry->jit_write_protect_supported = host.jit_write_protect_supported ? 1U : 0U;
  out_telemetry->reserved = 0U;
  CopyCStringBounded(out_telemetry->cpu_brand, sizeof(out_telemetry->cpu_brand),
                     std::string_view(host.cpu_brand.data()));

  return 0;
}

XelloEngine* xello_engine_create(void) {
  EnsureBridgeAndCoreCVarsRegistered();

  // BUG-16: Keep xello_engine_create() instant (<1 ms on @MainActor) with zero 512 MiB UMA,
  // Metal 4.1, or AUHAL allocation until a title session launches on the background worker thread.
  auto* engine = new (std::nothrow) XelloEngine{};
  return engine;
}

void xello_engine_destroy(XelloEngine* engine) {
  if (engine == nullptr) {
    return;
  }

  // CRIT-2: Drain all in-flight callbacks FIRST so no background thread can invoke user callbacks
  // after teardown begins. Also cancel/join any active rumble test pulse BEFORE releasing HID.
  engine->callbacks->ShutdownAndDrain();
  engine->rumble_pulses.CancelAllAndJoin();
  ShutdownAndReleaseIdleInput(engine);

  void* layer_to_release = nullptr;
  {
    std::scoped_lock gate_lock(engine->layer_gate->mutex);
    engine->layer_gate->shutting_down = true;
    layer_to_release = std::exchange(engine->layer_gate->retained_layer, nullptr);
  }

  std::shared_ptr<xello::runtime::Emulator> emu_to_shutdown;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    StopActiveSessionLocked(engine, nullptr);
    std::unique_lock emu_lock(engine->emulator_rw_mutex);
    emu_to_shutdown = std::move(engine->emulator);
  }

  if (emu_to_shutdown != nullptr) {
    emu_to_shutdown->SetPostProfileAppliedCallback({});
    if (auto* mac_input = GetMacInputSystem(emu_to_shutdown.get()); mac_input != nullptr) {
      mac_input->SetGuideButtonCallback(nullptr);
    }
    if (auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(
            emu_to_shutdown->graphics_system());
        m4 != nullptr) {
      m4->SetFramePresentCallback(nullptr);
    }
    if (emu_to_shutdown->HasAttachedPresentationLayer() && !IsOnMainThread()) {
      ReleaseReplacedEmulatorSafely(std::move(emu_to_shutdown));
    } else {
      emu_to_shutdown->Shutdown();
      emu_to_shutdown.reset();
    }
  }

  if (layer_to_release != nullptr) {
    ::CFRelease(static_cast<CFTypeRef>(layer_to_release));
  }

  delete engine;
}

int32_t xello_engine_get_audio_telemetry(const XelloEngine* engine,
                                         XelloAudioTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  const auto emu = AcquireEmulator(engine);
  const xello::apu::IAudioSystem* apu = (emu != nullptr) ? emu->audio_system() : nullptr;
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));
  if (apu == nullptr) {
    bool muted = false;
    bool force_stereo = false;
    {
      std::scoped_lock meta_lock(engine->meta_mutex);
      muted = engine->audio_muted;
      force_stereo = engine->audio_force_stereo;
    }
    out_telemetry->resample_ratio = 1.0;
    out_telemetry->hardware_buffer_frames = 256U;
    out_telemetry->headless_fallback = 1U;
    out_telemetry->muted = muted ? 1U : 0U;
    out_telemetry->force_stereo = force_stereo ? 1U : 0U;
    return 0;
  }

  const xello::apu::AudioTelemetry t = apu->CaptureTelemetry();
  out_telemetry->latency_ms = t.latency_ms;
  out_telemetry->resample_ratio = t.resample_ratio;
  out_telemetry->underruns = t.underruns;
  out_telemetry->overruns = t.overruns;
  out_telemetry->frames_rendered = t.frames_rendered;
  out_telemetry->frames_submitted = t.frames_submitted;
  out_telemetry->xma_packets_decoded = t.xma_packets_decoded;
  out_telemetry->xma_frames_decoded = t.xma_frames_decoded;
  out_telemetry->xma_contexts_active = t.xma_contexts_active;
  out_telemetry->xma_muted_contexts = t.xma_muted_contexts;
  out_telemetry->hardware_buffer_frames = t.hardware_buffer_frames;
  out_telemetry->queued_frames = t.queued_frames;
  out_telemetry->workgroup_joined = t.workgroup_joined ? 1U : 0U;
  out_telemetry->work_interval_active = t.work_interval_active ? 1U : 0U;
  out_telemetry->headless_fallback = t.headless_fallback ? 1U : 0U;
  out_telemetry->muted = apu->IsMuted() ? 1U : 0U;
  out_telemetry->force_stereo = apu->IsForceStereo() ? 1U : 0U;
  return 0;
}

int32_t xello_engine_get_input_telemetry(const XelloEngine* engine,
                                         XelloInputTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  const auto* mac_input = input_ref.input;
  if (mac_input == nullptr) {
    return -1;
  }

  const xello::hid::InputLatencyStats lat = mac_input->GetLatencyStats();
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));
  out_telemetry->poll_avg_us = lat.avg_poll_duration_us();
  out_telemetry->poll_max_us = lat.max_poll_duration_us();
  out_telemetry->total_polls = lat.total_polls;
  out_telemetry->last_event_to_poll_latency_ns = lat.last_event_to_poll_latency_ns;
  out_telemetry->connected_controllers = mac_input->ConnectedUserCount();
  out_telemetry->guide_button_action =
      static_cast<uint32_t>(ToBridgeGuideAction(mac_input->QueryGuideButtonSetting()));
  out_telemetry->keyboard_fallback_enabled = mac_input->IsKeyboardFallbackEnabled() ? 1U : 0U;
  out_telemetry->rumble_enabled = mac_input->IsRumbleEnabled() ? 1U : 0U;
  return 0;
}

int32_t xello_engine_get_controller_info(const XelloEngine* engine, uint32_t user_index,
                                         XelloControllerInfo* out_info) {
  if (engine == nullptr || out_info == nullptr || user_index >= xello::hid::max_input_users) {
    return -1;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  const auto* mac_input = input_ref.input;
  if (mac_input == nullptr) {
    return -1;
  }

  const xello::hid::ConnectedControllerInfo info = mac_input->GetControllerInfo(user_index);
  std::memset(out_info, 0, sizeof(*out_info));
  out_info->user_index = info.user_index;
  out_info->connected = info.connected ? 1U : 0U;
  out_info->controller_kind = static_cast<uint8_t>(info.kind);
  out_info->has_haptics = info.has_haptics ? 1U : 0U;
  out_info->has_dual_handle_haptics = info.has_dual_handle_haptics ? 1U : 0U;
  out_info->has_impulse_triggers = info.has_impulse_triggers ? 1U : 0U;
  out_info->has_adaptive_triggers = info.has_adaptive_triggers ? 1U : 0U;
  out_info->has_home_button = info.has_home_button ? 1U : 0U;
  out_info->has_elite_paddles = info.has_elite_paddles ? 1U : 0U;
  out_info->battery_level = info.battery_level;
  out_info->battery_state = static_cast<uint8_t>(info.battery_state);
  CopyCStringBounded(out_info->vendor_name, sizeof(out_info->vendor_name), info.vendor_name);
  CopyCStringBounded(out_info->product_category, sizeof(out_info->product_category),
                     info.product_category);
  return 0;
}

int32_t xello_engine_set_audio_muted_with_source(XelloEngine* engine, uint8_t muted,
                                                 XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool want_muted = (muted != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  (void)xello::apu::RegisterApuCVars();
  if (!SetBridgeCVar<bool>("apu", "mute", false, want_muted, cpp_src,
                           IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->audio_muted = want_muted;
    engine->audio_muted_is_configured = true;
    engine->audio_muted_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
      bool paused = false;
      {
        std::scoped_lock pause_lock(engine->pause_mutex);
        paused = engine->is_paused;
      }
      const bool eff_muted =
          is_rt ? want_muted
                : xello::base::CVarRegistry::Instance().Get<bool>("apu.mute").value_or(want_muted);
      apu->SetMuted(eff_muted || paused);
    }
  }
  return 0;
}

int32_t xello_engine_set_audio_muted_ex(XelloEngine* engine, uint8_t muted,
                                        uint8_t is_runtime_override) {
  return xello_engine_set_audio_muted_with_source(engine, muted,
                                                  ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_audio_muted(XelloEngine* engine, uint8_t muted) {
  return xello_engine_set_audio_muted_with_source(engine, muted, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

int32_t xello_engine_set_audio_force_stereo_with_source(XelloEngine* engine, uint8_t force_stereo,
                                                        XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool want_stereo = (force_stereo != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  (void)xello::apu::RegisterApuCVars();
  if (!SetBridgeCVar<bool>("apu", "force_stereo", false, want_stereo, cpp_src,
                           IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->audio_force_stereo = want_stereo;
    engine->audio_force_stereo_is_configured = true;
    engine->audio_force_stereo_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
      const bool eff_stereo = is_rt ? want_stereo
                                    : xello::base::CVarRegistry::Instance()
                                          .Get<bool>("apu.force_stereo")
                                          .value_or(want_stereo);
      apu->SetForceStereo(eff_stereo);
    }
  }
  return 0;
}

int32_t xello_engine_set_audio_force_stereo_ex(XelloEngine* engine, uint8_t force_stereo,
                                               uint8_t is_runtime_override) {
  return xello_engine_set_audio_force_stereo_with_source(engine, force_stereo,
                                                         ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_audio_force_stereo(XelloEngine* engine, uint8_t force_stereo) {
  return xello_engine_set_audio_force_stereo_with_source(engine, force_stereo,
                                                         XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

XelloGuideButtonAction xello_engine_query_guide_button_action(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_GUIDE_BUTTON_ACTION_UNKNOWN;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  if (input_ref.input == nullptr) {
    return XELLO_GUIDE_BUTTON_ACTION_UNKNOWN;
  }
  return ToBridgeGuideAction(input_ref.input->QueryGuideButtonSetting());
}

int32_t xello_engine_open_guide_button_settings(const XelloEngine* engine, char* error_buffer,
                                                uint32_t error_buffer_size) {
  if (error_buffer != nullptr && error_buffer_size > 0U) {
    error_buffer[0] = '\0';
  }
  if (engine == nullptr) {
    CopyCStringBounded(error_buffer, error_buffer_size, "XelloEngine is not initialized");
    return -1;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  if (input_ref.input == nullptr) {
    CopyCStringBounded(error_buffer, error_buffer_size, "XelloEngine is not initialized");
    return -1;
  }

  std::string err;
  const bool ok = input_ref.input->OpenGuideButtonSettings(&err);
  if (!ok && !err.empty()) {
    CopyCStringBounded(error_buffer, error_buffer_size, err);
  }
  return ok ? 0 : -1;
}

int32_t xello_engine_set_keyboard_key(XelloEngine* engine, uint16_t mac_key_code, uint8_t pressed) {
  if (engine == nullptr) {
    return -1;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  if (input_ref.input == nullptr) {
    return -1;
  }
  (void)input_ref.input->SetKeyState(mac_key_code, pressed != 0U);
  return 0;
}

int32_t xello_engine_reset_keyboard_state(XelloEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (auto* mac_input = GetMacInputSystem(emu.get()); mac_input != nullptr) {
      mac_input->ResetKeyboardState();
    }
    return 0;
  }
  std::shared_ptr<xello::hid::MacInputSystem> idle;
  {
    std::scoped_lock lock(engine->idle_input_mutex);
    idle = engine->idle_input;
  }
  if (idle != nullptr) {
    idle->ResetKeyboardState();
  }
  return 0;
}

int32_t xello_engine_set_guide_button_callback(XelloEngine* engine,
                                               XelloGuideButtonCallback callback, void* user_data) {
  if (engine == nullptr) {
    return -1;
  }
  {
    std::unique_lock lock(engine->callbacks->mutex);
    engine->callbacks->guide_callback = callback;
    engine->callbacks->guide_user_data = user_data;
    if (callback == nullptr) {
      engine->callbacks->WaitForGuideDrainLocked(lock);
    }
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    InstallGuideCallbackOnEmulator(emu.get(), engine->callbacks);
  } else {
    std::shared_ptr<xello::hid::MacInputSystem> idle;
    {
      std::scoped_lock lock(engine->idle_input_mutex);
      idle = engine->idle_input;
    }
    if (idle != nullptr) {
      InstallGuideCallbackOnMacInput(idle.get(), engine->callbacks);
    }
  }
  return 0;
}

int32_t xello_engine_get_performance_telemetry(const XelloEngine* engine,
                                               XelloPerformanceTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  const auto emu = AcquireEmulator(engine);
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));
  if (emu == nullptr) {
    static const bool k_supports_neural_accelerators =
        xello::gpu::metal4::ProbeMetalFxCapabilities().supports_neural_accelerators;
    bool aot_enabled = true;
    bool shader_enabled = true;
    xello::gpu::metal4::UpscalerMode upscaler = xello::gpu::metal4::UpscalerMode::kSpatial;
    bool frame_interp = false;
    bool neural_optflow = false;
    bool hdr_edr = true;
    std::uint32_t target_fps = 120U;
    {
      std::scoped_lock meta_lock(engine->meta_mutex);
      aot_enabled = engine->aot_cache_enabled;
      shader_enabled = engine->shader_cache_enabled;
      upscaler = engine->upscaler_mode;
      frame_interp = engine->frame_interpolation_enabled;
      neural_optflow = engine->neural_optical_flow_enabled;
      hdr_edr = engine->hdr_edr_enabled;
      target_fps = engine->target_fps;
    }
    float max_headroom = 1.0F;
    bool has_layer = false;
    {
      std::scoped_lock gate_lock(engine->layer_gate->mutex);
      max_headroom = engine->layer_gate->last_edr_headroom;
      has_layer =
          (!engine->layer_gate->shutting_down && engine->layer_gate->retained_layer != nullptr);
    }
    out_telemetry->target_fps = target_fps;
    out_telemetry->max_edr_headroom = max_headroom;
    out_telemetry->aot_enabled = aot_enabled ? 1U : 0U;
    out_telemetry->shader_archive_enabled = shader_enabled ? 1U : 0U;
    out_telemetry->upscaler_mode = static_cast<uint8_t>(upscaler);
    out_telemetry->frame_interpolation_enabled = frame_interp ? 1U : 0U;
    out_telemetry->hdr_edr_enabled = hdr_edr ? 1U : 0U;
    out_telemetry->supports_neural_accelerators = k_supports_neural_accelerators ? 1U : 0U;
    out_telemetry->layer_attached = has_layer ? 1U : 0U;
    out_telemetry->neural_optical_flow_enabled = neural_optflow ? 1U : 0U;
    out_telemetry->neural_optical_flow_active = 0U;
    return 0;
  }

  const xello::runtime::TelemetrySnapshot snap = emu->CaptureTelemetry();
  bool fallback_neural_optflow = false;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    fallback_neural_optflow = engine->neural_optical_flow_enabled;
  }
  out_telemetry->aot_warm_load_ms = snap.aot_warm_load_ms;
  out_telemetry->shader_archive_load_ms = snap.shader_archive_load_ms;
  out_telemetry->metalfx_last_spatial_gpu_ms = snap.metalfx_last_spatial_gpu_ms;
  out_telemetry->metalfx_last_temporal_gpu_ms = snap.metalfx_last_temporal_gpu_ms;
  out_telemetry->metalfx_last_interpolation_gpu_ms = snap.metalfx_last_interpolation_gpu_ms;
  out_telemetry->display_link_frame_interval_ms = snap.display_link_frame_interval_ms;
  out_telemetry->aot_warm_loaded_functions = snap.aot_warm_loaded_functions;
  out_telemetry->aot_active_functions = snap.aot_active_functions;
  out_telemetry->aot_background_compiled_functions = snap.aot_background_compiled_functions;
  out_telemetry->aot_warm_boot_wx_toggles = snap.aot_warm_boot_wx_toggles;
  out_telemetry->aot_gameplay_wx_toggles = snap.aot_gameplay_wx_toggles;
  out_telemetry->aot_smc_invalidations = snap.aot_smc_invalidations;
  out_telemetry->shader_archive_lookup_compiles = snap.shader_archive_lookup_compiles;
  out_telemetry->shader_archive_flush_count = snap.shader_archive_flush_count;
  out_telemetry->shader_archive_bytes_on_disk = snap.shader_archive_bytes_on_disk;
  out_telemetry->shader_archive_corrupt_recoveries = snap.shader_archive_corrupt_recoveries;
  out_telemetry->metalfx_spatial_passes = snap.metalfx_spatial_passes;
  out_telemetry->metalfx_temporal_passes = snap.metalfx_temporal_passes;
  out_telemetry->metalfx_interpolation_passes = snap.metalfx_interpolation_passes;
  out_telemetry->display_link_callbacks = snap.display_link_callbacks;
  out_telemetry->display_link_frames_presented = snap.display_link_frames_presented;
  out_telemetry->target_fps = snap.target_fps;
  out_telemetry->max_edr_headroom = snap.max_edr_headroom;
  out_telemetry->aot_enabled = snap.aot_enabled ? 1U : 0U;
  out_telemetry->aot_warm_cache_loaded = snap.aot_warm_cache_loaded ? 1U : 0U;
  out_telemetry->shader_archive_enabled = snap.shader_archive_enabled ? 1U : 0U;
  out_telemetry->shader_archive_loaded = snap.shader_archive_loaded ? 1U : 0U;
  out_telemetry->upscaler_mode = snap.upscaler_mode;
  out_telemetry->frame_interpolation_enabled = snap.frame_interpolation_enabled ? 1U : 0U;
  out_telemetry->hdr_edr_enabled = snap.hdr_edr_enabled ? 1U : 0U;
  out_telemetry->hdr_edr_active = snap.hdr_edr_active ? 1U : 0U;
  out_telemetry->supports_neural_accelerators = snap.supports_neural_accelerators ? 1U : 0U;
  out_telemetry->layer_attached = snap.layer_attached ? 1U : 0U;
  PopulateNeuralOpticalFlowTelemetry(snap, out_telemetry, fallback_neural_optflow);
  return 0;
}

int32_t xello_engine_set_upscaler_mode_with_source(XelloEngine* engine, XelloUpscalerMode mode,
                                                   XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  xello::gpu::metal4::UpscalerMode cpp_mode = xello::gpu::metal4::UpscalerMode::kSpatial;
  switch (mode) {
    case XELLO_UPSCALER_MODE_NONE:
      cpp_mode = xello::gpu::metal4::UpscalerMode::kNone;
      break;
    case XELLO_UPSCALER_MODE_SPATIAL:
      cpp_mode = xello::gpu::metal4::UpscalerMode::kSpatial;
      break;
    case XELLO_UPSCALER_MODE_TEMPORAL:
      cpp_mode = xello::gpu::metal4::UpscalerMode::kTemporal;
      break;
    default:
      return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<std::string>("gpu", "upscaler", "spatial",
                                  std::string(xello::gpu::metal4::UpscalerModeName(cpp_mode)),
                                  cpp_src, IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->upscaler_mode = cpp_mode;
    engine->upscaler_mode_is_configured = true;
    engine->upscaler_mode_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    const xello::gpu::metal4::UpscalerMode eff_mode =
        is_rt ? cpp_mode
              : xello::gpu::metal4::ParseUpscalerMode(
                    xello::gpu::metal4::GetMetalFxCVarSettings().upscaler);
    emu->SetUpscalerMode(eff_mode);
  }
  return 0;
}

int32_t xello_engine_set_upscaler_mode_ex(XelloEngine* engine, XelloUpscalerMode mode,
                                          uint8_t is_runtime_override) {
  return xello_engine_set_upscaler_mode_with_source(engine, mode,
                                                    ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_upscaler_mode(XelloEngine* engine, XelloUpscalerMode mode) {
  return xello_engine_set_upscaler_mode_with_source(engine, mode, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

int32_t xello_engine_set_frame_interpolation_with_source(XelloEngine* engine, uint8_t enabled,
                                                         XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<bool>("gpu", "frame_interpolation", false, flag, cpp_src,
                           IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->frame_interpolation_enabled = flag;
    engine->frame_interpolation_is_configured = true;
    engine->frame_interpolation_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    const bool eff_flag =
        is_rt ? flag : xello::gpu::metal4::GetMetalFxCVarSettings().frame_interpolation;
    emu->SetFrameInterpolationEnabled(eff_flag);
  }
  return 0;
}

int32_t xello_engine_set_frame_interpolation_ex(XelloEngine* engine, uint8_t enabled,
                                                uint8_t is_runtime_override) {
  return xello_engine_set_frame_interpolation_with_source(engine, enabled,
                                                          ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_frame_interpolation(XelloEngine* engine, uint8_t enabled) {
  return xello_engine_set_frame_interpolation_with_source(engine, enabled,
                                                          XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

int32_t xello_engine_set_neural_optical_flow_with_source(XelloEngine* engine, uint8_t enabled,
                                                         XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  RegisterNeuralOpticalFlowCVar();
  if (!SetBridgeCVar<bool>("gpu", "neural_optical_flow", false, flag, cpp_src,
                           IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->neural_optical_flow_enabled = flag;
    engine->neural_optical_flow_is_configured = true;
    engine->neural_optical_flow_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    const bool eff_flag = is_rt ? flag : QueryNeuralOpticalFlowCVar();
    ForwardNeuralOpticalFlow(emu.get(), eff_flag);
  }
  return 0;
}

int32_t xello_engine_set_neural_optical_flow_ex(XelloEngine* engine, uint8_t enabled,
                                                uint8_t is_runtime_override) {
  return xello_engine_set_neural_optical_flow_with_source(engine, enabled,
                                                          ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_neural_optical_flow(XelloEngine* engine, uint8_t enabled) {
  return xello_engine_set_neural_optical_flow_with_source(engine, enabled,
                                                          XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint8_t xello_engine_get_neural_optical_flow(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 0U;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (const auto live = QueryEmulatorNeuralOpticalFlow(emu.get()); live.has_value()) {
      return *live ? 1U : 0U;
    }
  }
  return QueryNeuralOpticalFlowCVar() ? 1U : 0U;
}

int32_t xello_engine_set_hdr_edr_with_source(XelloEngine* engine, uint8_t enabled,
                                             XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<bool>("gpu", "hdr_edr", true, flag, cpp_src, IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->hdr_edr_enabled = flag;
    engine->hdr_edr_is_configured = true;
    engine->hdr_edr_is_runtime_override = is_rt;
  }

  const auto emu = AcquireEmulator(engine);
  if (emu == nullptr) {
    return 0;
  }
  const bool eff_flag = is_rt ? flag : xello::gpu::metal4::GetMetalFxCVarSettings().hdr_edr;
  // CRIT-3 / S6-APP-02: Never mutate CAMetalLayer or query NSScreen off the main thread; update
  // Emulator pending state immediately and dispatch Metal4 main-thread reconfiguration async.
  emu->SetHdrEdrEnabled(eff_flag);
  if (!IsOnMainThread()) {
    auto* task = new (std::nothrow) MainQueueHdrTask{.weak_emu = emu, .enabled = eff_flag};
    if (task != nullptr) {
      ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueHdrTask);
    }
  }
  return 0;
}

int32_t xello_engine_set_hdr_edr_ex(XelloEngine* engine, uint8_t enabled,
                                    uint8_t is_runtime_override) {
  return xello_engine_set_hdr_edr_with_source(engine, enabled,
                                              ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_hdr_edr(XelloEngine* engine, uint8_t enabled) {
  return xello_engine_set_hdr_edr_with_source(engine, enabled, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

int32_t xello_engine_set_target_fps_with_source(XelloEngine* engine, uint32_t target_fps,
                                                XelloCVarSource source) {
  if (engine == nullptr || target_fps > 240U) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<std::int64_t>("gpu", "target_fps", 120, static_cast<std::int64_t>(target_fps),
                                   cpp_src, IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->target_fps = target_fps;
    engine->target_fps_is_configured = true;
    engine->target_fps_is_runtime_override = is_rt;
  }

  const auto emu = AcquireEmulator(engine);
  if (emu == nullptr) {
    return 0;
  }
  const std::int64_t fx_fps = xello::gpu::metal4::GetMetalFxCVarSettings().target_fps;
  const std::uint32_t eff_fps =
      is_rt ? target_fps : ((fx_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_fps));
  emu->SetTargetFps(eff_fps);
  if (!IsOnMainThread()) {
    auto* task = new (std::nothrow) MainQueueTargetFpsTask{.weak_emu = emu, .target_fps = eff_fps};
    if (task != nullptr) {
      ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueTargetFpsTask);
    }
  }
  return 0;
}

int32_t xello_engine_set_target_fps_ex(XelloEngine* engine, uint32_t target_fps,
                                       uint8_t is_runtime_override) {
  return xello_engine_set_target_fps_with_source(engine, target_fps,
                                                 ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_target_fps(XelloEngine* engine, uint32_t target_fps) {
  return xello_engine_set_target_fps_with_source(engine, target_fps,
                                                 XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

int32_t xello_engine_set_resolution_scale_with_source(XelloEngine* engine, uint32_t scale,
                                                      XelloCVarSource source) {
  if (engine == nullptr || scale < k_min_resolution_scale || scale > k_max_resolution_scale) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  RegisterResolutionScaleCVar();
  if (!SetBridgeCVar<std::int64_t>("gpu", "resolution_scale", 1, static_cast<std::int64_t>(scale),
                                   cpp_src, IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->resolution_scale = scale;
    engine->resolution_scale_is_configured = true;
    engine->resolution_scale_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    const std::uint32_t eff_scale = is_rt ? scale : QueryResolutionScaleCVar();
    ForwardResolutionScale(emu.get(), eff_scale);
  }
  return 0;
}

int32_t xello_engine_set_resolution_scale_ex(XelloEngine* engine, uint32_t scale,
                                             uint8_t is_runtime_override) {
  return xello_engine_set_resolution_scale_with_source(engine, scale,
                                                       ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_resolution_scale(XelloEngine* engine, uint32_t scale) {
  return xello_engine_set_resolution_scale_with_source(engine, scale,
                                                       XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint32_t xello_engine_get_resolution_scale(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 1U;
  }
  return QueryResolutionScaleCVar();
}

int32_t xello_engine_set_rumble_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                    XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::hid::EnsureHidCVarsRegistered();
  if (!SetBridgeCVar<bool>("hid", "rumble", true, flag, cpp_src, IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->rumble_enabled = flag;
    engine->rumble_is_configured = true;
    engine->rumble_is_runtime_override = is_rt;
  }
  const bool eff_flag =
      is_rt ? flag : xello::base::CVarRegistry::Instance().Get<bool>("hid.rumble").value_or(flag);
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (auto* mac_input = GetMacInputSystem(emu.get()); mac_input != nullptr) {
      mac_input->SetRumbleEnabled(eff_flag);
    }
  } else {
    std::shared_ptr<xello::hid::MacInputSystem> idle;
    {
      std::scoped_lock lock(engine->idle_input_mutex);
      idle = engine->idle_input;
    }
    if (idle != nullptr) {
      idle->SetRumbleEnabled(eff_flag);
    }
  }
  return 0;
}

int32_t xello_engine_set_rumble_enabled_ex(XelloEngine* engine, uint8_t enabled,
                                           uint8_t is_runtime_override) {
  return xello_engine_set_rumble_enabled_with_source(engine, enabled,
                                                     ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_rumble_enabled(XelloEngine* engine, uint8_t enabled) {
  return xello_engine_set_rumble_enabled_with_source(engine, enabled,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint8_t xello_engine_get_rumble_enabled(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 1U;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (const auto* mac_input = GetMacInputSystem(emu.get()); mac_input != nullptr) {
      return mac_input->IsRumbleEnabled() ? 1U : 0U;
    }
  }
  std::shared_ptr<xello::hid::MacInputSystem> idle;
  {
    std::scoped_lock lock(engine->idle_input_mutex);
    idle = engine->idle_input;
  }
  if (idle != nullptr) {
    return idle->IsRumbleEnabled() ? 1U : 0U;
  }
  xello::hid::EnsureHidCVarsRegistered();
  return xello::base::CVarRegistry::Instance().Get<bool>("hid.rumble").value_or(true) ? 1U : 0U;
}

int32_t xello_engine_test_controller_rumble(XelloEngine* engine, uint32_t user_index) {
  if (engine == nullptr || user_index >= xello::hid::max_input_users) {
    return -1;
  }
  ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  xello::hid::IInputSystem* target_input = input_ref.input;
  std::shared_ptr<xello::runtime::Emulator> fallback_emu;
  if (target_input == nullptr) {
    fallback_emu = AcquireEmulator(engine);
    if (fallback_emu != nullptr) {
      target_input = fallback_emu->input_system();
    }
  }
  if (target_input == nullptr) {
    return -1;
  }
  constexpr xello::hid::XInputVibration k_test_pulse{
      .left_motor_speed = 32000U,
      .right_motor_speed = 24000U,
  };
  if (target_input->SetState(user_index, k_test_pulse) != xello::hid::InputResult::kSuccess) {
    return -1;
  }
  std::shared_ptr<xello::runtime::Emulator> retained_emu =
      (input_ref.emu != nullptr) ? std::move(input_ref.emu) : std::move(fallback_emu);
  engine->rumble_pulses.ScheduleStop(std::move(retained_emu), std::move(input_ref.idle_input),
                                     target_input, user_index, std::chrono::milliseconds(250));
  return 0;
}

int32_t xello_engine_set_aot_cache_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                       XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::cpu::aot::RegisterAotCVars();
  if (!SetBridgeCVar<bool>("cpu", "aot_enabled", true, flag, cpp_src,
                           IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->aot_cache_enabled = flag;
    engine->aot_cache_is_configured = true;
    engine->aot_cache_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr && emu->IsInitialized()) {
    emu->SyncRuntimeCVarsToSubsystems();
  }
  return 0;
}

int32_t xello_engine_set_aot_cache_enabled_ex(XelloEngine* engine, uint8_t enabled,
                                              uint8_t is_runtime_override) {
  return xello_engine_set_aot_cache_enabled_with_source(engine, enabled,
                                                        ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_aot_cache_enabled(XelloEngine* engine, uint8_t enabled) {
  return xello_engine_set_aot_cache_enabled_with_source(engine, enabled,
                                                        XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint8_t xello_engine_get_aot_cache_enabled(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 1U;
  }
  xello::cpu::aot::RegisterAotCVars();
  return xello::base::CVarRegistry::Instance().Get<bool>("cpu.aot_enabled").value_or(true) ? 1U
                                                                                           : 0U;
}

int32_t xello_engine_set_shader_cache_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                          XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::gpu::metal4::RegisterShaderCacheCVars();
  if (!SetBridgeCVar<bool>("gpu", "shader_cache_enabled", true, flag, cpp_src,
                           IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->shader_cache_enabled = flag;
    engine->shader_cache_is_configured = true;
    engine->shader_cache_is_runtime_override = is_rt;
  }
  return 0;
}

int32_t xello_engine_set_shader_cache_enabled_ex(XelloEngine* engine, uint8_t enabled,
                                                 uint8_t is_runtime_override) {
  return xello_engine_set_shader_cache_enabled_with_source(engine, enabled,
                                                           ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_shader_cache_enabled(XelloEngine* engine, uint8_t enabled) {
  return xello_engine_set_shader_cache_enabled_with_source(engine, enabled,
                                                           XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint8_t xello_engine_get_shader_cache_enabled(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 1U;
  }
  xello::gpu::metal4::RegisterShaderCacheCVars();
  return xello::gpu::metal4::IsShaderCacheEnabled() ? 1U : 0U;
}

int32_t xello_engine_attach_metal_layer(XelloEngine* engine, void* ca_metal_layer) {
  if (engine == nullptr) {
    return -1;
  }
  if (ca_metal_layer == nullptr) {
    return xello_engine_detach_metal_layer(engine);
  }

  // CRIT-2: Retain CAMetalLayer via CFRetain before replacing stored pointer so a concurrently
  // dismantled NSView can never create a dangling pointer inside XelloEngine.
  ::CFRetain(static_cast<CFTypeRef>(ca_metal_layer));
  void* previous_layer = nullptr;
  bool shutting_down = false;
  bool defer_until_profile = false;
  {
    std::scoped_lock gate_lock(engine->layer_gate->mutex);
    shutting_down = engine->layer_gate->shutting_down;
    if (!shutting_down) {
      previous_layer = std::exchange(engine->layer_gate->retained_layer, ca_metal_layer);
      defer_until_profile = !engine->layer_gate->profile_ready;
    }
  }
  if (shutting_down) {
    ::CFRelease(static_cast<CFTypeRef>(ca_metal_layer));
    return -1;
  }

  bool ok = true;
  if (!defer_until_profile) {
    if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
      if (IsOnMainThread()) {
        bool hdr_edr = true;
        bool hdr_edr_rt = false;
        std::uint32_t target_fps = 120U;
        bool target_fps_rt = false;
        {
          std::scoped_lock lock(engine->meta_mutex);
          hdr_edr = engine->hdr_edr_enabled;
          hdr_edr_rt = engine->hdr_edr_is_runtime_override;
          target_fps = engine->target_fps;
          target_fps_rt = engine->target_fps_is_runtime_override;
        }
        emu->SyncPresentationSettingsOnMainThread();
        ApplyEffectiveLayerPresentationSettings(emu.get(), hdr_edr, hdr_edr_rt, target_fps,
                                                target_fps_rt);
        ok = emu->AttachPresentationLayer(ca_metal_layer);
        if (!ok) {
          void* rollback_layer = nullptr;
          {
            std::scoped_lock gate_lock(engine->layer_gate->mutex);
            if (engine->layer_gate->retained_layer == ca_metal_layer) {
              rollback_layer = std::exchange(engine->layer_gate->retained_layer, previous_layer);
              previous_layer = nullptr;
            }
          }
          if (rollback_layer != nullptr) {
            ::CFRelease(static_cast<CFTypeRef>(rollback_layer));
          }
        }
      } else {
        // CRIT-3: Never configure CAMetalLayer or attach CAMetalDisplayLink off the main thread.
        ScheduleMainThreadLayerAttachIfPresent(engine, emu);
      }
    }
  }

  if (previous_layer != nullptr) {
    ::CFRelease(static_cast<CFTypeRef>(previous_layer));
  }
  return ok ? 0 : -1;
}

int32_t xello_engine_detach_metal_layer(XelloEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  void* previous_layer = nullptr;
  {
    std::scoped_lock gate_lock(engine->layer_gate->mutex);
    previous_layer = std::exchange(engine->layer_gate->retained_layer, nullptr);
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (IsOnMainThread() || !emu->HasAttachedPresentationLayer()) {
      emu->DetachPresentationLayer();
    } else {
      // CRIT-3: Detach CAMetalDisplayLink on main thread asynchronously.
      auto* task = new (std::nothrow) OffloadEmulatorTask{.emu = emu};
      if (task != nullptr) {
        ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueDetachThenOffloadTask);
      }
    }
  }
  if (previous_layer != nullptr) {
    ::CFRelease(static_cast<CFTypeRef>(previous_layer));
  }
  return 0;
}

int32_t xello_engine_reconfigure_metal_layer(XelloEngine* engine, float max_edr_headroom) {
  if (engine == nullptr) {
    return -1;
  }
  const float sanitized_headroom =
      (std::isfinite(max_edr_headroom) && max_edr_headroom >= 1.0F) ? max_edr_headroom : 1.0F;
  {
    std::scoped_lock gate_lock(engine->layer_gate->mutex);
    engine->layer_gate->last_edr_headroom = sanitized_headroom;
  }
  const auto emu = AcquireEmulator(engine);
  if (emu == nullptr) {
    return 0;
  }
  bool hdr_enabled = true;
  bool hdr_edr_rt = false;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    hdr_enabled = engine->hdr_edr_enabled;
    hdr_edr_rt = engine->hdr_edr_is_runtime_override;
  }
  if (auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
      m4 != nullptr && m4->display_link() != nullptr && m4->HasAttachedPresentationLayer()) {
    if (IsOnMainThread()) {
      xello::gpu::metal4::DisplayLayerConfig layer_cfg{};
      layer_cfg.request_hdr_edr =
          hdr_edr_rt ? hdr_enabled : xello::gpu::metal4::GetMetalFxCVarSettings().hdr_edr;
      layer_cfg.display_max_edr_headroom = sanitized_headroom;
      (void)m4->display_link()->ReconfigureLayer(layer_cfg);
    }
  }
  return 0;
}

int32_t xello_inspect_game_package(const char* path, const char* profiles_dir,
                                   XelloGameMetadata* out_meta) {
  return xello_inspect_game_package_with_fallback(path, profiles_dir, nullptr, out_meta);
}

int32_t xello_inspect_game_package_with_fallback(const char* path, const char* user_profiles_dir,
                                                 const char* bundled_profiles_dir,
                                                 XelloGameMetadata* out_meta) {
  if (out_meta == nullptr) {
    return -1;
  }
  if (path == nullptr || path[0] == '\0') {
    std::memset(out_meta, 0, sizeof(*out_meta));
    return -1;
  }
  const fs::path user_prof = (user_profiles_dir != nullptr && user_profiles_dir[0] != '\0')
                                 ? fs::path(user_profiles_dir)
                                 : fs::path{};
  const fs::path bundled_prof = (bundled_profiles_dir != nullptr && bundled_profiles_dir[0] != '\0')
                                    ? fs::path(bundled_profiles_dir)
                                    : fs::path{};
  return InspectGamePackageInternal(fs::path(path), user_prof, bundled_prof, out_meta, nullptr);
}

int32_t xello_inspect_package_executables(const char* container_path,
                                          XelloExecutableEntry* out_entries, uint32_t max_entries,
                                          uint32_t* out_count) {
  if (out_count != nullptr) {
    *out_count = 0U;
  }
  if (container_path == nullptr || container_path[0] == '\0' || out_count == nullptr) {
    return -1;
  }
  if (max_entries > 0U && out_entries == nullptr) {
    return -1;
  }

  const fs::path pkg_path(container_path);
  std::error_code ec;
  if (!fs::exists(pkg_path, ec)) {
    return -1;
  }

  xello::kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations();

  std::vector<DiscoveredExecutable> valid_entries;
  const bool is_direct_xex =
      fs::is_regular_file(pkg_path, ec) && ToLowerAscii(pkg_path.extension().string()) == ".xex";

  if (is_direct_xex) {
    xello::kernel::XexModule xex_mod;
    const xello::kernel::XexLoadResult load_res =
        xex_mod.LoadFromHostFile(pkg_path, /*memory=*/nullptr, key_ring);
    if (!load_res.headers_parsed) {
      return -1;
    }
    valid_entries.push_back(DiscoveredExecutable{
        .relative_path = pkg_path.filename().string(),
        .title_id = xex_mod.title_id(),
        .depth = 0U,
        .is_root_default = true,
    });
  } else {
    xello::vfs::VirtualFileSystem local_vfs;
    const xello::vfs::AutoMountResult mount =
        local_vfs.AutoMountPackage(pkg_path, xello::vfs::kCdromDevicePath,
                                   /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      return -1;
    }

    std::uint32_t fallback_title_id = 0U;
    if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device);
        stfs != nullptr) {
      fallback_title_id = stfs->header_info().title_id;
    } else if (const auto* svod =
                   dynamic_cast<const xello::vfs::XContentContainerDevice*>(mount.device);
               svod != nullptr) {
      fallback_title_id = svod->header_info().title_id;
    }

    std::vector<DiscoveredExecutable> discovered;
    std::size_t visited = 0U;
    CollectVfsExecutables(mount.device->root_entry(), "", 0U, &visited, &discovered);

    std::ranges::sort(discovered, [](const DiscoveredExecutable& a, const DiscoveredExecutable& b) {
      if (a.is_root_default != b.is_root_default) {
        return a.is_root_default;
      }
      if (a.depth != b.depth) {
        return a.depth < b.depth;
      }
      return ToLowerAscii(a.relative_path) < ToLowerAscii(b.relative_path);
    });

    valid_entries.reserve(discovered.size());
    for (DiscoveredExecutable& candidate : discovered) {
      xello::kernel::XexModule xex_mod;
      const xello::kernel::XexLoadResult load_res = xex_mod.LoadFromVfs(
          BuildGameVfsPath(candidate.relative_path), local_vfs, /*memory=*/nullptr, key_ring);
      if (!load_res.headers_parsed) {
        continue;
      }
      candidate.title_id = (xex_mod.title_id() != 0U) ? xex_mod.title_id() : fallback_title_id;
      valid_entries.push_back(std::move(candidate));
    }
  }

  if (max_entries == 0U && out_entries == nullptr) {
    *out_count = static_cast<uint32_t>(valid_entries.size());
    return 0;
  }

  const std::size_t to_copy = std::min<std::size_t>(valid_entries.size(), max_entries);
  for (std::size_t i = 0U; i < to_copy; ++i) {
    std::memset(&out_entries[i], 0, sizeof(out_entries[i]));
    CopyCStringBounded(out_entries[i].relative_path, sizeof(out_entries[i].relative_path),
                       valid_entries[i].relative_path);
    out_entries[i].title_id = valid_entries[i].title_id;
    out_entries[i].is_default = (i == 0U) ? 1U : 0U;
  }
  *out_count = static_cast<uint32_t>(to_copy);
  return 0;
}

int32_t xello_engine_launch_title_async(XelloEngine* engine, const char* path,
                                        const char* profiles_dir, const char* patches_dir) {
  if (engine == nullptr || path == nullptr || path[0] == '\0') {
    return -1;
  }
  const fs::path prof_path =
      (profiles_dir != nullptr && profiles_dir[0] != '\0') ? fs::path(profiles_dir) : fs::path{};
  const fs::path patch_path =
      (patches_dir != nullptr && patches_dir[0] != '\0') ? fs::path(patches_dir) : fs::path{};

  std::vector<XelloSessionState> pending_notifications;
  int32_t status = -1;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    status = StartTitleSessionLocked(engine, fs::path(path), {}, prof_path, patch_path,
                                     &pending_notifications);
  }
  NotifySessionStates(engine, pending_notifications);
  return status;
}

int32_t xello_engine_launch_executable_async(XelloEngine* engine, const char* container_path,
                                             const char* xex_relative_path,
                                             const char* profiles_dir, const char* patches_dir) {
  if (engine == nullptr || container_path == nullptr || container_path[0] == '\0') {
    return -1;
  }
  const std::string_view rel =
      (xex_relative_path != nullptr && xex_relative_path[0] != '\0') ? xex_relative_path : "";
  const fs::path prof_path =
      (profiles_dir != nullptr && profiles_dir[0] != '\0') ? fs::path(profiles_dir) : fs::path{};
  const fs::path patch_path =
      (patches_dir != nullptr && patches_dir[0] != '\0') ? fs::path(patches_dir) : fs::path{};

  std::vector<XelloSessionState> pending_notifications;
  int32_t status = -1;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    status = StartTitleSessionLocked(engine, fs::path(container_path), rel, prof_path, patch_path,
                                     &pending_notifications);
  }
  NotifySessionStates(engine, pending_notifications);
  return status;
}

int32_t xello_engine_pause(XelloEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  const XelloSessionState cur = engine->session_state.load(std::memory_order_acquire);
  if (cur == XELLO_SESSION_PAUSED) {
    return 0;
  }
  if (cur != XELLO_SESSION_RUNNING) {
    return -1;
  }

  const auto emu = AcquireEmulator(engine);
  bool transitioned = false;
  {
    std::scoped_lock lock(engine->pause_mutex, engine->state_mutex);
    if (engine->session_state.load(std::memory_order_acquire) != XELLO_SESSION_RUNNING ||
        engine->stop_requested.load(std::memory_order_acquire)) {
      return -1;
    }
    engine->suspended_thread_ids.clear();
    if (emu != nullptr && emu->IsInitialized()) {
      if (xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
        const auto threads = ks->GetAllThreads();
        for (const auto& thread : threads) {
          if (thread && !thread->is_terminated()) {
            (void)thread->Suspend();
            engine->suspended_thread_ids.push_back(thread->thread_id());
          }
        }
      }
      SetDisplayLinkPausedThreadSafe(emu, true);
      if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
        apu->SetMuted(true);
      }
    }
    xello::base::SetGuestClockPaused(true);
    engine->is_paused = true;
    engine->session_state.store(XELLO_SESSION_PAUSED, std::memory_order_release);
    transitioned = true;
  }
  if (transitioned) {
    engine->callbacks->InvokeState(XELLO_SESSION_PAUSED);
  }
  return 0;
}

int32_t xello_engine_resume(XelloEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  const XelloSessionState cur = engine->session_state.load(std::memory_order_acquire);
  if (cur == XELLO_SESSION_RUNNING) {
    return 0;
  }
  if (cur != XELLO_SESSION_PAUSED) {
    return -1;
  }

  const auto emu = AcquireEmulator(engine);
  ResumePausedResources(engine, emu);
  TransitionSessionState(engine, XELLO_SESSION_RUNNING, XELLO_SESSION_PAUSED,
                         /*require_not_stopping=*/true);
  return 0;
}

int32_t xello_engine_reset(XelloEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  std::vector<XelloSessionState> pending_notifications;
  int32_t status = -1;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    fs::path title_path;
    std::string xex_relative_path;
    fs::path profiles_dir;
    fs::path patches_dir;
    {
      std::scoped_lock meta_lock(engine->meta_mutex);
      title_path = engine->last_title_path;
      xex_relative_path = engine->last_xex_relative_path;
      profiles_dir = engine->last_profiles_dir;
      patches_dir = engine->last_patches_dir;
    }
    if (title_path.empty()) {
      return -1;
    }
    status = StartTitleSessionLocked(engine, title_path, xex_relative_path, profiles_dir,
                                     patches_dir, &pending_notifications);
  }
  NotifySessionStates(engine, pending_notifications);
  return status;
}

int32_t xello_engine_stop(XelloEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  std::vector<XelloSessionState> pending_notifications;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    StopActiveSessionLocked(engine, &pending_notifications);
    // BUG-16: Release the 512 MiB UMA + Metal + AUHAL Emulator back to macOS on Stop so
    // returning to the idle Library never retains a dormant 512 MiB arena or spikes >1 GiB next.
    ShutdownAndReleaseCurrentEmulator(engine, /*honor_stop_request=*/false);
    {
      std::scoped_lock meta_lock(engine->meta_mutex);
      engine->active_title_id = 0U;
      engine->active_media_id = 0U;
      engine->active_title_name.clear();
      engine->audio_muted_is_runtime_override = false;
      engine->audio_force_stereo_is_runtime_override = false;
      engine->upscaler_mode_is_runtime_override = false;
      engine->edram_mode_is_runtime_override = false;
      engine->readback_mode_is_runtime_override = false;
      engine->license_mask_is_runtime_override = false;
      engine->frame_interpolation_is_runtime_override = false;
      engine->neural_optical_flow_is_runtime_override = false;
      engine->hdr_edr_is_runtime_override = false;
      engine->target_fps_is_runtime_override = false;
      engine->resolution_scale_is_runtime_override = false;
      engine->rumble_is_runtime_override = false;
      engine->aot_cache_is_runtime_override = false;
      engine->shader_cache_is_runtime_override = false;
      engine->network_mode_is_runtime_override = false;
    }
    SyncGlobalCVarsBeforeTitleLaunch(engine);
  }
  NotifySessionStates(engine, pending_notifications);
  return 0;
}

int32_t xello_engine_swap_disc(XelloEngine* engine, const char* utf8_disc_path) {
  if (engine == nullptr) {
    return -1;
  }
  if (utf8_disc_path == nullptr || utf8_disc_path[0] == '\0') {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->last_error = "empty_disc_path";
    return -2;
  }
  const auto emu = AcquireEmulator(engine);
  if (!IsEngineSessionActive(engine) || emu == nullptr) {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->last_error = "no_active_session";
    return -3;
  }

  std::string swap_err;
  if (!emu->SwapDisc(fs::path(utf8_disc_path), &swap_err)) {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->last_error = swap_err.empty() ? std::string("disc_swap_failed") : std::move(swap_err);
    return -4;
  }

  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->last_error.clear();
  }
  return 0;
}

uint64_t xello_engine_get_disc_swap_generation(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 0ULL;
  }
  const auto emu = AcquireEmulator(engine);
  return (emu != nullptr) ? emu->DiscSwapGeneration() : 0ULL;
}

uint64_t xello_recommend_texture_cache_budget_mib(uint64_t unified_memory_bytes) {
  xello::runtime::HostCapabilityProbe probe = xello::runtime::HostCapabilityProbe::DetectLiveHost();
  probe.unified_memory_bytes = unified_memory_bytes;
  return xello::runtime::RecommendHostTierDefaults(probe).texture_cache_budget_mib;
}

XelloSessionState xello_engine_get_session_state(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_SESSION_IDLE;
  }
  return engine->session_state.load(std::memory_order_acquire);
}

int32_t xello_engine_get_runtime_snapshot(const XelloEngine* engine,
                                          XelloRuntimeSnapshot* out_snapshot) {
  if (engine == nullptr || out_snapshot == nullptr) {
    return -1;
  }
  std::memset(out_snapshot, 0, sizeof(*out_snapshot));
  out_snapshot->state = engine->session_state.load(std::memory_order_acquire);
  out_snapshot->resident_memory_bytes = QueryResidentMemoryBytes();

  std::uint64_t pre_compiled = 0ULL;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    out_snapshot->active_title_id = engine->active_title_id;
    out_snapshot->active_media_id = engine->active_media_id;
    out_snapshot->compiled_functions = engine->last_compiled_functions;
    out_snapshot->hle_calls_total = engine->last_hle_calls_total;
    pre_compiled = engine->pre_launch_compiled_functions;
    CopyCStringBounded(out_snapshot->active_title_name, sizeof(out_snapshot->active_title_name),
                       engine->active_title_name);
    CopyCStringBounded(out_snapshot->last_error, sizeof(out_snapshot->last_error),
                       engine->last_error);
  }

  std::uint64_t observed_frames = 0ULL;
  double dl_interval_ms = 0.0;
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    const xello::runtime::TelemetrySnapshot snap = emu->CaptureTelemetry();
    if (snap.title_id != 0U && out_snapshot->active_title_id == 0U) {
      out_snapshot->active_title_id = snap.title_id;
    }
    if (snap.media_id != 0U && out_snapshot->active_media_id == 0U) {
      out_snapshot->active_media_id = snap.media_id;
    }
    out_snapshot->active_threads = snap.guest_threads_active;
    if (const xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
      out_snapshot->active_threads = static_cast<uint32_t>(ks->ActiveThreadCount());
      out_snapshot->hle_calls_total =
          std::max(out_snapshot->hle_calls_total, ks->hle_dispatcher().TotalDispatchedCalls());
    }
    if (const xello::cpu::a64::A64Backend* a64 = emu->a64_backend(); a64 != nullptr) {
      const std::uint64_t total_compiled = a64->stats().functions_compiled;
      const std::uint64_t session_compiled =
          (total_compiled >= pre_compiled) ? (total_compiled - pre_compiled) : total_compiled;
      out_snapshot->compiled_functions =
          std::max(out_snapshot->compiled_functions, session_compiled);
    }
    observed_frames = snap.swap_count;
    dl_interval_ms = snap.display_link_frame_interval_ms;
    if (const auto* m4 =
            dynamic_cast<const xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
        m4 != nullptr) {
      const xello::gpu::metal4::Metal4GraphicsStats gs = m4->Stats();
      out_snapshot->gpu_draws = gs.draws_executed;
      out_snapshot->tier_a_passes = gs.tier_a_passes;
      out_snapshot->tier_b_passes = gs.tier_b_passes;
      out_snapshot->memexport_draws = gs.memexport_draws;
      // MED-4: Track authentic guest swaps separately from 120 Hz DisplayLink cadence.
      observed_frames = std::max(observed_frames, gs.swaps_committed);
    }
  }

  engine->frame_timing->Sync(observed_frames, dl_interval_ms);
  out_snapshot->frame_count = observed_frames;
  {
    std::scoped_lock ring_lock(engine->frame_timing->mutex);
    out_snapshot->fps = engine->frame_timing->last_fps;
    out_snapshot->frame_time_ms = engine->frame_timing->last_frame_time_ms;
  }
  return 0;
}

int32_t xello_engine_set_state_change_callback(XelloEngine* engine,
                                               XelloStateChangeCallback callback, void* user_data) {
  if (engine == nullptr) {
    return -1;
  }
  std::unique_lock lock(engine->callbacks->mutex);
  engine->callbacks->state_callback = callback;
  engine->callbacks->state_user_data = user_data;
  if (callback == nullptr) {
    engine->callbacks->WaitForStateDrainLocked(lock);
  }
  return 0;
}

int32_t xello_engine_set_edram_mode_with_source(XelloEngine* engine, XelloEdramMode mode,
                                                XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  xello::gpu::metal4::EdramModeOverride cpp_mode = xello::gpu::metal4::EdramModeOverride::kAuto;
  switch (mode) {
    case XELLO_EDRAM_MODE_AUTO:
      cpp_mode = xello::gpu::metal4::EdramModeOverride::kAuto;
      break;
    case XELLO_EDRAM_MODE_TIER_A:
      cpp_mode = xello::gpu::metal4::EdramModeOverride::kTierA;
      break;
    case XELLO_EDRAM_MODE_TIER_B:
      cpp_mode = xello::gpu::metal4::EdramModeOverride::kTierB;
      break;
    default:
      return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  xello::gpu::metal4::RegisterEdramModeCVar();
  const std::string mode_str(xello::gpu::metal4::EdramModeOverrideName(cpp_mode));
  if (!SetBridgeCVar<std::string>("gpu", "edram_mode", "auto", mode_str, cpp_src,
                                  IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->edram_mode = cpp_mode;
    engine->edram_mode_is_configured = true;
    engine->edram_mode_is_runtime_override = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  }
  return 0;
}

int32_t xello_engine_set_edram_mode_ex(XelloEngine* engine, XelloEdramMode mode,
                                       uint8_t is_runtime_override) {
  return xello_engine_set_edram_mode_with_source(engine, mode,
                                                 ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_edram_mode(XelloEngine* engine, XelloEdramMode mode) {
  // CRIT-4: Global settings write at kGlobalToml so per-title profiles (kProfileToml) win.
  return xello_engine_set_edram_mode_with_source(engine, mode, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

XelloEdramMode xello_engine_get_edram_mode(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_EDRAM_MODE_AUTO;
  }
  return ToBridgeEdramMode(xello::gpu::metal4::GetConfiguredEdramModeOverride());
}

int32_t xello_engine_set_readback_mode_with_source(XelloEngine* engine, XelloReadbackMode mode,
                                                   XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  xello::gpu::metal4::ReadbackMode cpp_mode = xello::gpu::metal4::ReadbackMode::kAuto;
  switch (mode) {
    case XELLO_READBACK_MODE_AUTO:
      cpp_mode = xello::gpu::metal4::ReadbackMode::kAuto;
      break;
    case XELLO_READBACK_MODE_NONE:
      cpp_mode = xello::gpu::metal4::ReadbackMode::kNone;
      break;
    case XELLO_READBACK_MODE_FAST:
      cpp_mode = xello::gpu::metal4::ReadbackMode::kFast;
      break;
    case XELLO_READBACK_MODE_FULL:
      cpp_mode = xello::gpu::metal4::ReadbackMode::kFull;
      break;
    default:
      return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt_override = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::gpu::metal4::RegisterReadbackModeCVar();
  const std::string mode_str(xello::gpu::metal4::ReadbackModeName(cpp_mode));
  if (!SetBridgeCVar<std::string>("gpu", "readback_mode", "auto", mode_str, cpp_src,
                                  IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->readback_mode = cpp_mode;
    engine->readback_mode_is_configured = true;
    engine->readback_mode_is_runtime_override = is_rt_override;
  }
  if (is_rt_override) {
    if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
      if (auto* m4 =
              dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
          m4 != nullptr) {
        m4->SetReadbackMode(cpp_mode);
      }
    }
  }
  return 0;
}

int32_t xello_engine_set_readback_mode_ex(XelloEngine* engine, XelloReadbackMode mode,
                                          uint8_t is_runtime_override) {
  return xello_engine_set_readback_mode_with_source(engine, mode,
                                                    ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_readback_mode(XelloEngine* engine, XelloReadbackMode mode) {
  // CRIT-4: Global settings write at kGlobalToml so per-title profiles (kProfileToml) win.
  return xello_engine_set_readback_mode_with_source(engine, mode, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

XelloReadbackMode xello_engine_get_readback_mode(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_READBACK_MODE_AUTO;
  }
  bool use_runtime_override = false;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    use_runtime_override = engine->readback_mode_is_runtime_override;
  }
  if (use_runtime_override) {
    if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
      if (const auto* m4 =
              dynamic_cast<const xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
          m4 != nullptr) {
        return ToBridgeReadbackMode(m4->GetReadbackMode());
      }
    }
  }
  return ToBridgeReadbackMode(xello::gpu::metal4::GetConfiguredReadbackMode());
}

int32_t xello_engine_set_license_mask_with_source(XelloEngine* engine, uint32_t mask,
                                                  XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt_override = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  (void)xello::kernel::xam::QueryLicenseMaskCVar();
  const auto signed_mask = static_cast<std::int64_t>(static_cast<std::int32_t>(mask));
  if (!SetBridgeCVar<std::int64_t>("xam", "license_mask", -1, signed_mask, cpp_src,
                                   IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->license_mask_is_configured = true;
    engine->license_mask_is_runtime_override = is_rt_override;
    engine->license_mask = mask;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
      if (xello::kernel::xam::XamState* xam = xello::kernel::xam::FindXamState(*ks);
          xam != nullptr) {
        if (is_rt_override) {
          xam->content_manager().SetLicenseMask(mask);
        } else {
          xam->content_manager().ResetLicenseMaskToCVar();
        }
      }
    }
  }
  return 0;
}

int32_t xello_engine_set_license_mask_ex(XelloEngine* engine, uint32_t mask,
                                         uint8_t is_runtime_override) {
  return xello_engine_set_license_mask_with_source(engine, mask,
                                                   ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_license_mask(XelloEngine* engine, uint32_t mask) {
  // CRIT-4: Global settings write at kGlobalToml so per-title profiles (kProfileToml) win.
  return xello_engine_set_license_mask_with_source(engine, mask, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint32_t xello_engine_get_license_mask(const XelloEngine* engine) {
  if (engine == nullptr) {
    return xello::kernel::xam::default_offline_license_mask;
  }
  return xello::kernel::xam::QueryLicenseMaskCVar();
}

int32_t xello_engine_read_profile_toml(const char* profiles_dir, uint32_t title_id, char* out_buf,
                                       uint32_t buf_size) {
  if (profiles_dir == nullptr || profiles_dir[0] == '\0' || title_id == 0U || out_buf == nullptr ||
      buf_size == 0U) {
    return -1;
  }
  out_buf[0] = '\0';

  const fs::path dir(profiles_dir);
  const std::string upper_hex = xello::runtime::TitleProfile::FormatTitleId(title_id);
  fs::path candidate = dir / (upper_hex + ".toml");
  std::error_code ec;
  if (!fs::exists(candidate, ec)) {
    const fs::path lower_candidate = dir / (ToLowerAscii(upper_hex) + ".toml");
    if (fs::exists(lower_candidate, ec)) {
      candidate = lower_candidate;
    } else {
      return -1;
    }
  }

  std::ifstream in(candidate, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return -1;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string content = ss.str();
  if (content.size() + 1U > static_cast<std::size_t>(buf_size)) {
    CopyCStringBounded(out_buf, buf_size, content);
    return -1;
  }
  CopyCStringBounded(out_buf, buf_size, content);
  return 0;
}

int32_t xello_engine_write_profile_toml(const char* profiles_dir, uint32_t title_id,
                                        const char* toml_utf8) {
  if (profiles_dir == nullptr || profiles_dir[0] == '\0' || title_id == 0U ||
      toml_utf8 == nullptr) {
    return -1;
  }

  const xello::runtime::TitleProfileLoadResult parsed =
      xello::runtime::TitleProfile::ParseFromString(toml_utf8);
  if (!parsed.ok) {
    return -1;
  }
  if (parsed.profile.title_id != 0U && parsed.profile.title_id != title_id) {
    return -1;
  }

  const fs::path dir(profiles_dir);
  std::error_code ec;
  (void)fs::create_directories(dir, ec);
  if (ec) {
    return -1;
  }

  const std::string hex = xello::runtime::TitleProfile::FormatTitleId(title_id);
  const fs::path final_path = dir / (hex + ".toml");
  const std::uint64_t seq = g_profile_write_seq.fetch_add(1U, std::memory_order_relaxed);
  const fs::path tmp_path =
      dir / (hex + ".toml.tmp." + std::to_string(::getpid()) + "." + std::to_string(seq));

  {
    std::ofstream out(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      return -1;
    }
    const std::size_t len = std::strlen(toml_utf8);
    if (len > 0U) {
      out.write(toml_utf8, static_cast<std::streamsize>(len));
    }
    out.flush();
    if (!out.good()) {
      (void)fs::remove(tmp_path, ec);
      return -1;
    }
  }

  fs::rename(tmp_path, final_path, ec);
  if (ec) {
    (void)fs::remove(tmp_path, ec);
    return -1;
  }
  return 0;
}

int32_t xello_engine_set_patch_overrides_dir(XelloEngine* engine, const char* overrides_dir) {
  if (engine == nullptr) {
    return -1;
  }
  std::scoped_lock meta_lock(engine->meta_mutex);
  engine->patch_overrides_dir = (overrides_dir != nullptr) ? std::string(overrides_dir) : "";
  return 0;
}

int32_t xello_patches_list_for_title(const char* patches_dir, const char* overrides_dir,
                                     uint32_t title_id, XelloTitlePatchInfo* out_items,
                                     uint32_t capacity, uint32_t* out_count) {
  if (out_count != nullptr) {
    *out_count = 0U;
  }
  if (patches_dir == nullptr || patches_dir[0] == '\0' || title_id == 0U || out_count == nullptr) {
    return -1;
  }
  if (capacity > 0U && out_items == nullptr) {
    return -1;
  }

  const fs::path overrides_path =
      (overrides_dir != nullptr && overrides_dir[0] != '\0') ? fs::path(overrides_dir) : fs::path{};
  const std::vector<xello::runtime::TitlePatchMetadata> patches =
      xello::runtime::Patcher::QueryTitlePatches(fs::path(patches_dir), overrides_path, title_id);

  if (capacity == 0U && out_items == nullptr) {
    *out_count = static_cast<uint32_t>(patches.size());
    return 0;
  }

  const std::size_t to_copy = std::min<std::size_t>(patches.size(), capacity);
  for (std::size_t i = 0U; i < to_copy; ++i) {
    std::memset(&out_items[i], 0, sizeof(out_items[i]));
    CopyCStringBounded(out_items[i].name, sizeof(out_items[i].name), patches[i].name);
    CopyCStringBounded(out_items[i].desc, sizeof(out_items[i].desc), patches[i].desc);
    CopyCStringBounded(out_items[i].author, sizeof(out_items[i].author), patches[i].author);
    CopyCStringBounded(out_items[i].source_file, sizeof(out_items[i].source_file),
                       patches[i].source_file);
    out_items[i].entry_count = patches[i].entry_count;
    out_items[i].default_enabled = patches[i].default_enabled;
    out_items[i].is_enabled = patches[i].is_enabled;
    out_items[i].has_user_override = patches[i].has_user_override;
  }
  *out_count = static_cast<uint32_t>(to_copy);
  return 0;
}

int32_t xello_patches_set_enabled(const char* overrides_dir, uint32_t title_id,
                                  const char* patch_name, bool enabled) {
  if (overrides_dir == nullptr || overrides_dir[0] == '\0' || title_id == 0U ||
      patch_name == nullptr || patch_name[0] == '\0') {
    return -1;
  }
  const bool ok = xello::runtime::PatchUserOverrideStore::SetPatchEnabled(
      fs::path(overrides_dir), title_id, patch_name, enabled);
  return ok ? 0 : -1;
}

int32_t xello_patches_reset_overrides(const char* overrides_dir, uint32_t title_id) {
  if (overrides_dir == nullptr || overrides_dir[0] == '\0' || title_id == 0U) {
    return -1;
  }
  const bool ok =
      xello::runtime::PatchUserOverrideStore::ResetOverrides(fs::path(overrides_dir), title_id);
  return ok ? 0 : -1;
}

int32_t xello_engine_copy_frame_times(const XelloEngine* engine, double* out_ms_ring,
                                      uint32_t max_count, uint32_t* out_written) {
  if (engine == nullptr || out_ms_ring == nullptr || out_written == nullptr) {
    return -1;
  }
  *out_written = 0U;
  if (max_count == 0U) {
    return 0;
  }

  std::scoped_lock lock(engine->frame_timing->mutex);
  const std::size_t to_copy = std::min<std::size_t>(max_count, engine->frame_timing->count);
  const std::size_t oldest_idx =
      (engine->frame_timing->write_idx + k_frame_ring_capacity - to_copy) % k_frame_ring_capacity;
  for (std::size_t i = 0U; i < to_copy; ++i) {
    out_ms_ring[i] = engine->frame_timing->frame_times_ms[(oldest_idx + i) % k_frame_ring_capacity];
  }
  *out_written = static_cast<uint32_t>(to_copy);
  return 0;
}

int32_t xello_engine_clear_caches(XelloEngine* engine, uint8_t clear_aot, uint8_t clear_shaders) {
  if (engine == nullptr) {
    return -1;
  }

  // BUG-16: Serialize cache deletion under lifecycle_mutex and strictly require IDLE state so
  // live .mtl4archive / .xlaot files can NEVER be unlinked during active gameplay or loading.
  std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
  if (engine->session_state.load(std::memory_order_acquire) != XELLO_SESSION_IDLE) {
    return -1;
  }
  if (clear_aot == 0U && clear_shaders == 0U) {
    return 0;
  }

  fs::path aot_dir;
  fs::path shader_dir;
  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (clear_aot != 0U) {
      aot_dir = !emu->config().aot_cache_dir.empty() ? emu->config().aot_cache_dir
                                                     : xello::cpu::aot::DefaultCacheDirectory();
      if (emu->aot_cache() != nullptr && emu->aot_cache()->IsInitialized()) {
        emu->aot_cache()->WaitForBackgroundIdle();
      }
    }
    if (clear_shaders != 0U) {
      shader_dir = xello::gpu::metal4::ResolveShaderCacheDirectory(emu->config().shader_cache_dir);
      if (auto* m4 =
              dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
          m4 != nullptr && m4->pipeline_cache() != nullptr) {
        m4->pipeline_cache()->CloseTitleArchive(/*flush_before_close=*/false);
      }
    }
  } else {
    if (clear_aot != 0U) {
      aot_dir = xello::cpu::aot::DefaultCacheDirectory();
    }
    if (clear_shaders != 0U) {
      shader_dir = xello::gpu::metal4::ResolveShaderCacheDirectory({});
    }
  }

  if (clear_aot != 0U) {
    RemoveMatchingCacheFiles(aot_dir, ".xlaot");
  }
  if (clear_shaders != 0U) {
    RemoveMatchingCacheFiles(shader_dir, ".mtl4archive");
  }
  return 0;
}

// ============================================================================
// ARCH-1: Thin Playtest, Framebuffer PNG & Metal .gputrace Capture Hooks
// ============================================================================

int32_t xello_engine_set_virtual_gamepad(XelloEngine* engine, uint32_t user_index,
                                         const XelloVirtualGamepad* gamepad) {
  if (engine == nullptr || gamepad == nullptr || user_index >= xello::hid::max_input_users) {
    return -1;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  if (input_ref.input == nullptr) {
    return -1;
  }
  xello::hid::XInputGamepad pad{};
  pad.buttons = gamepad->buttons;
  pad.left_trigger = gamepad->left_trigger;
  pad.right_trigger = gamepad->right_trigger;
  pad.thumb_lx = gamepad->thumb_lx;
  pad.thumb_ly = gamepad->thumb_ly;
  pad.thumb_rx = gamepad->thumb_rx;
  pad.thumb_ry = gamepad->thumb_ry;
  input_ref.input->SetVirtualState(user_index, pad);
  return 0;
}

int32_t xello_engine_clear_virtual_gamepad(XelloEngine* engine, uint32_t user_index) {
  if (engine == nullptr || user_index >= xello::hid::max_input_users) {
    return -1;
  }
  const ActiveMacInputRef input_ref = AcquireActiveMacInput(engine);
  if (input_ref.input == nullptr) {
    return -1;
  }
  input_ref.input->ClearVirtualState(user_index);
  return 0;
}

int32_t xello_engine_capture_frame_png(XelloEngine* engine, const char* out_png_path) {
  if (engine == nullptr || out_png_path == nullptr || out_png_path[0] == '\0') {
    return -1;
  }
  const auto emu = AcquireEmulator(engine);
  if (emu == nullptr || emu->graphics_system() == nullptr) {
    return -1;
  }

  xello::runtime::RgbaImage img{};
  bool has_frame = false;

  if (const auto* m4 =
          dynamic_cast<const xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
      m4 != nullptr) {
    if (m4->ReadbackLastFrameRGBA8(&img.rgba, &img.width, &img.height) && !img.empty()) {
      has_frame = true;
    }
  }

  if (!has_frame && TryReadGuestFrontbufferRgba8(*emu, &img) && !img.empty()) {
    has_frame = true;
  }

  if (!has_frame && emu->graphics_system()->swap_count() > 0U) {
    const xello::gpu::DisplayMode mode = emu->graphics_system()->GetCurrentDisplayMode();
    const std::uint32_t w = (mode.width > 0U && mode.width <= 4096U) ? mode.width : k_base_rt_width;
    const std::uint32_t h =
        (mode.height > 0U && mode.height <= 4096U) ? mode.height : k_base_rt_height;
    img.width = w;
    img.height = h;
    img.rgba.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U, 0U);
    for (std::size_t i = 3U; i < img.rgba.size(); i += 4U) {
      img.rgba[i] = 255U;
    }
    has_frame = true;
  }

  if (!has_frame || img.empty()) {
    return -1;
  }

  std::vector<std::uint8_t> png_bytes;
  std::string err;
  if (!xello::runtime::EncodePngRgba8(img, &png_bytes, &err) || png_bytes.empty()) {
    return -1;
  }

  const fs::path dst_path(out_png_path);
  std::error_code ec;
  if (dst_path.has_parent_path()) {
    (void)fs::create_directories(dst_path.parent_path(), ec);
    if (ec) {
      return -1;
    }
  }
  std::ofstream out(dst_path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return -1;
  }
  out.write(reinterpret_cast<const char*>(png_bytes.data()),
            static_cast<std::streamsize>(png_bytes.size()));
  out.flush();
  return out.good() ? 0 : -1;
}

int32_t xello_engine_request_gpu_trace(XelloEngine* engine, const char* out_gputrace_path) {
  if (engine == nullptr || out_gputrace_path == nullptr || out_gputrace_path[0] == '\0') {
    return -1;
  }
  const fs::path trace_path(out_gputrace_path);
  std::error_code ec;
  if (trace_path.has_parent_path()) {
    (void)fs::create_directories(trace_path.parent_path(), ec);
    if (ec) {
      return -1;
    }
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->pending_gpu_trace_path = trace_path;
  }
  const auto emu = AcquireEmulator(engine);
  if (emu == nullptr) {
    return 0;
  }
  auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
  if (m4 == nullptr) {
    return -1;
  }
  const std::uint64_t next_frame = m4->swap_count() + 1U;
  m4->ConfigureFrameCapture(next_frame, trace_path);
  return 0;
}

int32_t xello_engine_set_network_mode_with_source(XelloEngine* engine, XelloNetworkMode mode,
                                                  XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  if (mode != XELLO_NETWORK_MODE_OFFLINE && mode != XELLO_NETWORK_MODE_SYSTEM_LINK) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  xello::net::RegisterNetworkCVars();
  const std::string mode_str = (mode == XELLO_NETWORK_MODE_SYSTEM_LINK) ? "system_link" : "offline";
  if (!SetBridgeCVar<std::string>("net", "mode", std::string("offline"), mode_str, cpp_src,
                                  IsEngineSessionActive(engine))) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->network_mode = mode;
    engine->network_mode_is_configured = true;
    engine->network_mode_is_runtime_override = is_rt;
  }
  if (const auto emu = AcquireEmulator(engine); emu != nullptr && emu->IsInitialized()) {
    emu->SyncRuntimeCVarsToSubsystems();
  }
  return 0;
}

int32_t xello_engine_set_network_mode_ex(XelloEngine* engine, XelloNetworkMode mode,
                                         uint8_t is_runtime_override) {
  return xello_engine_set_network_mode_with_source(engine, mode,
                                                   ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_network_mode(XelloEngine* engine, XelloNetworkMode mode) {
  return xello_engine_set_network_mode_with_source(engine, mode, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

XelloNetworkMode xello_engine_get_network_mode(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_NETWORK_MODE_OFFLINE;
  }
  xello::net::RegisterNetworkCVars();
  const xello::net::NetworkCVarSettings settings = xello::net::GetNetworkCVarSettings();
  return (xello::net::ParseNetworkMode(settings.mode) != xello::net::NetworkMode::kOffline)
             ? XELLO_NETWORK_MODE_SYSTEM_LINK
             : XELLO_NETWORK_MODE_OFFLINE;
}

int32_t xello_engine_get_network_telemetry(const XelloEngine* engine,
                                           XelloNetworkTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));
  CopyCStringBounded(out_telemetry->service_type, sizeof(out_telemetry->service_type),
                     xello::net::bonjour_service_type);

  xello::net::RegisterNetworkCVars();
  const xello::net::NetworkCVarSettings cvar_settings = xello::net::GetNetworkCVarSettings();

  if (const auto emu = AcquireEmulator(engine); emu != nullptr) {
    if (const auto net = emu->network_system_shared(); net != nullptr) {
      const xello::net::NetworkMode live_mode = net->mode();
      out_telemetry->mode = (live_mode != xello::net::NetworkMode::kOffline)
                                ? XELLO_NETWORK_MODE_SYSTEM_LINK
                                : XELLO_NETWORK_MODE_OFFLINE;
      out_telemetry->initialized = net->IsInitialized() ? 1U : 0U;

      xello::net::XnAddr xnaddr{};
      (void)net->GetTitleXnAddr(&xnaddr);
      out_telemetry->local_virtual_ipv4 = xnaddr.ina;
      CopyCStringBounded(out_telemetry->local_ipv4_text, sizeof(out_telemetry->local_ipv4_text),
                         xello::net::FormatIpv4Address(xnaddr.ina));

      const std::vector<xello::net::SystemLinkPeer> peers = net->DiscoverSystemLinkPeers();
      out_telemetry->discovered_peer_count = static_cast<uint32_t>(peers.size());

      if (const auto* mac_net = dynamic_cast<const xello::net::MacNetworkSystem*>(net.get());
          mac_net != nullptr) {
        out_telemetry->bonjour_active = mac_net->is_bonjour_active() ? 1U : 0U;
        out_telemetry->system_link_port = mac_net->system_link_port();
        out_telemetry->active_socket_count = QueryMacNetworkActiveSocketCount(mac_net);
      } else {
        out_telemetry->bonjour_active = 0U;
        out_telemetry->system_link_port = cvar_settings.system_link_port;
        out_telemetry->active_socket_count = 0U;
      }
      return 0;
    }
  }

  const xello::net::NetworkMode cfg_mode = xello::net::ParseNetworkMode(cvar_settings.mode);
  out_telemetry->mode = (cfg_mode != xello::net::NetworkMode::kOffline)
                            ? XELLO_NETWORK_MODE_SYSTEM_LINK
                            : XELLO_NETWORK_MODE_OFFLINE;
  out_telemetry->initialized = 0U;
  out_telemetry->bonjour_active = 0U;
  out_telemetry->system_link_port = cvar_settings.system_link_port;
  out_telemetry->discovered_peer_count = 0U;
  out_telemetry->active_socket_count = 0U;
  if (out_telemetry->mode == XELLO_NETWORK_MODE_OFFLINE) {
    out_telemetry->local_virtual_ipv4 = xello::net::inaddr_loopback;
    CopyCStringBounded(out_telemetry->local_ipv4_text, sizeof(out_telemetry->local_ipv4_text),
                       xello::net::FormatIpv4Address(xello::net::inaddr_loopback));
  } else {
    out_telemetry->local_virtual_ipv4 = 0U;
    out_telemetry->local_ipv4_text[0] = '\0';
  }
  return 0;
}

}  // extern "C"
