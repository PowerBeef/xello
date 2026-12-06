// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/threading.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xthread.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"

#include "bridge_internal.h"

#include <CoreFoundation/CoreFoundation.h>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::bridge::detail {

namespace {

namespace fs = std::filesystem;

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

struct MainQueueAttachTask {
  std::weak_ptr<xello::runtime::Emulator> weak_emu;
  std::shared_ptr<LayerGate> gate;
  void* retained_layer = nullptr;
  bool hdr_edr = true;
  bool hdr_edr_is_runtime_override = false;
  std::uint32_t target_fps = 120U;
  bool target_fps_is_runtime_override = false;
};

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
  fs::path user_profiles_dir;
  fs::path patches_dir;
  fs::path patch_overrides_dir;
  {
    std::scoped_lock lock(engine->meta_mutex);
    title_path = engine->last_title_path;
    xex_relative_path = engine->last_xex_relative_path;
    profiles_dir = engine->last_profiles_dir;
    user_profiles_dir = engine->user_profiles_dir;
    patches_dir = engine->last_patches_dir;
    patch_overrides_dir = engine->patch_overrides_dir;
  }

  XelloGameMetadata meta{};
  std::string inspect_err;
  if (InspectGamePackageInternal(title_path, user_profiles_dir, profiles_dir, &meta, &inspect_err,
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
  cfg.user_profiles_dir = std::move(user_profiles_dir);
  cfg.patches_dir = std::move(patches_dir);
  cfg.patch_overrides_dir = patch_overrides_dir;
  cfg.enable_vblank_thread = true;
  cfg.enable_audio_pump = true;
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

  // BUG-16: Transition LOADING -> RUNNING strictly AFTER LaunchTitle creates and registers the
  // guest main_thread in KernelState (fixing the early Pause race where Pause fired before any
  // guest XThread existed to suspend!).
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

  // [P2-BRG-04]: Route both default and explicit relative `.xex` launches through
  // Emulator::LaunchTitle so `disc:` symlink, `active_disc_path_`, and pre-load TU overlays are
  // always configured identically.
  const xello::runtime::BootReport report =
      xex_relative_path.empty()
          ? next_emu->LaunchTitle(title_path, /*run_timeout_ms=*/0U)
          : next_emu->LaunchTitle(title_path, xex_relative_path, /*run_timeout_ms=*/0U);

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

  // [P0-BRG-02]: Unconditionally clear every transient per-session runtime override AND CVar
  // kRuntimeOverride/kProfileToml layers before launching the new title so mid-game tweaks from
  // Title A NEVER promote into kGlobalToml or override Title B's profile!
  ClearAllRuntimeOverrides(engine);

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

}  // namespace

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
    hdr_edr = engine->hdr_edr_enabled.EffectiveOr(true);
    hdr_edr_rt = engine->hdr_edr_enabled.HasRuntimeOverride();
    target_fps = engine->target_fps.EffectiveOr(120U);
    target_fps_rt = engine->target_fps.HasRuntimeOverride();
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

void DispatchMainQueueDetachThenOffload(std::shared_ptr<xello::runtime::Emulator> emu) {
  auto* task = new (std::nothrow) OffloadEmulatorTask{.emu = std::move(emu)};
  if (task != nullptr) {
    ::dispatch_async_f(dispatch_get_main_queue(), task, &ExecuteMainQueueDetachThenOffloadTask);
  }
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
    DispatchMainQueueDetachThenOffload(std::move(old_emu));
    return;
  }
  if (old_emu->HasAttachedPresentationLayer()) {
    old_emu->DetachPresentationLayer();
  }
  old_emu.reset();
}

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

void ResumePausedResources(XelloEngine* engine,
                           const std::shared_ptr<xello::runtime::Emulator>& emu) {
  std::scoped_lock pause_lock(engine->pause_mutex);
  if (!engine->is_paused) {
    if (engine->dpc_pause_gate != nullptr) {
      engine->dpc_pause_gate->Release();
    }
    return;
  }
  if (engine->dpc_pause_gate != nullptr) {
    engine->dpc_pause_gate->Release();
  }
  xello::base::SetGuestClockPaused(false);
  if (emu != nullptr && emu->IsInitialized()) {
    if (engine->paused_vblank_stopped) {
      if (auto* null_gfx = dynamic_cast<xello::gpu::NullGraphicsSystem*>(emu->graphics_system());
          null_gfx != nullptr && null_gfx->IsInitialized()) {
        null_gfx->StartVBlankThread();
      }
    }
    SetDisplayLinkPausedThreadSafe(emu, false);
    if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
      bool fallback_muted = false;
      {
        std::scoped_lock meta_lock(engine->meta_mutex);
        fallback_muted = engine->audio_muted.EffectiveOr(false);
      }
      const bool eff_muted =
          xello::base::CVarRegistry::Instance().Get<bool>("apu.mute").value_or(fallback_muted);
      apu->SetMuted(eff_muted);
    }
    if (xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
      for (const std::uint32_t tid : engine->suspended_thread_ids) {
        if (auto thread = ks->GetThreadById(tid); thread) {
          (void)thread->Resume();
        }
      }
    }
  }
  engine->paused_vblank_stopped = false;
  engine->suspended_thread_ids.clear();
  engine->is_paused = false;
}

}  // namespace xello::bridge::detail

using namespace xello::bridge::detail;

extern "C" {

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

int32_t xello_engine_launch_title_async(XelloEngine* engine, const char* path,
                                        const char* profiles_dir, const char* patches_dir) {
  if (engine == nullptr || path == nullptr || path[0] == '\0') {
    return -1;
  }
  const std::filesystem::path prof_path = (profiles_dir != nullptr && profiles_dir[0] != '\0')
                                              ? std::filesystem::path(profiles_dir)
                                              : std::filesystem::path{};
  const std::filesystem::path patch_path = (patches_dir != nullptr && patches_dir[0] != '\0')
                                               ? std::filesystem::path(patches_dir)
                                               : std::filesystem::path{};

  std::vector<XelloSessionState> pending_notifications;
  int32_t status = -1;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    status = StartTitleSessionLocked(engine, std::filesystem::path(path), {}, prof_path, patch_path,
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
  const std::filesystem::path prof_path = (profiles_dir != nullptr && profiles_dir[0] != '\0')
                                              ? std::filesystem::path(profiles_dir)
                                              : std::filesystem::path{};
  const std::filesystem::path patch_path = (patches_dir != nullptr && patches_dir[0] != '\0')
                                               ? std::filesystem::path(patches_dir)
                                               : std::filesystem::path{};

  std::vector<XelloSessionState> pending_notifications;
  int32_t status = -1;
  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    status = StartTitleSessionLocked(engine, std::filesystem::path(container_path), rel, prof_path,
                                     patch_path, &pending_notifications);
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
    engine->paused_vblank_stopped = false;
    xello::base::SetGuestClockPaused(true);

    if (emu != nullptr && emu->IsInitialized()) {
      // [P2-BRG-03]: Pause host VBlank & DPC/timer delivery alongside guest threads, and loop
      // suspending newly-registered threads until quiescent so child ExCreateThread spawns racing
      // with Pause cannot escape unsuspended.
      if (auto* null_gfx = dynamic_cast<xello::gpu::NullGraphicsSystem*>(emu->graphics_system());
          null_gfx != nullptr && null_gfx->IsVBlankThreadRunning()) {
        null_gfx->StopVBlankThread();
        engine->paused_vblank_stopped = true;
      }
      SetDisplayLinkPausedThreadSafe(emu, true);
      if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
        apu->SetMuted(true);
      }
      if (const auto ks = emu->kernel_state_shared(); ks != nullptr) {
        if (engine->dpc_pause_gate != nullptr) {
          engine->dpc_pause_gate->Engage();
          std::weak_ptr<xello::kernel::KernelState> weak_ks = ks;
          auto gate = engine->dpc_pause_gate;
          ks->QueueHostDpc([gate = std::move(gate), weak_ks = std::move(weak_ks)]() {
            gate->WaitWhilePaused(weak_ks);
          });
        }

        std::unordered_set<std::uint32_t> suspended_set;
        constexpr std::size_t k_max_converge_passes = 32U;
        bool confirmed_quiescent = false;
        for (std::size_t pass = 0U; pass < k_max_converge_passes; ++pass) {
          std::size_t newly_suspended = 0U;
          const auto threads = ks->GetAllThreads();
          for (const auto& thread : threads) {
            if (!thread || thread->is_terminated()) {
              continue;
            }
            const std::uint32_t tid = thread->thread_id();
            if (suspended_set.insert(tid).second) {
              (void)thread->Suspend();
              engine->suspended_thread_ids.push_back(tid);
              ++newly_suspended;
            }
          }
          if (newly_suspended == 0U) {
            if (confirmed_quiescent) {
              break;
            }
            confirmed_quiescent = true;
            std::this_thread::yield();
          } else {
            confirmed_quiescent = false;
          }
        }
      }
    }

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
    std::filesystem::path title_path;
    std::string xex_relative_path;
    std::filesystem::path profiles_dir;
    std::filesystem::path patches_dir;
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
    }
    // [P0-BRG-02]: Unconditionally clear all transient runtime_override fields + CVar layers so
    // mid-game tweaks NEVER promote into kGlobalToml or leak into subsequent titles.
    ClearAllRuntimeOverrides(engine);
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
  if (!emu->SwapDisc(std::filesystem::path(utf8_disc_path), &swap_err)) {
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

XelloSessionState xello_engine_get_session_state(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_SESSION_IDLE;
  }
  return engine->session_state.load(std::memory_order_acquire);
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

  std::filesystem::path aot_dir;
  std::filesystem::path shader_dir;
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

}  // extern "C"
