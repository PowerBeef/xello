// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/bridge/xmetal_bridge.h"

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/clock.h"
#include "xmetal/base/cvar.h"
#include "xmetal/base/host_telemetry.h"
#include "xmetal/base/threading.h"
#include "xmetal/base/version.h"
#include "xmetal/cpu/a64/a64_backend.h"
#include "xmetal/cpu/aot/aot_cache_manager.h"
#include "xmetal/cpu/aot/aot_format.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/gpu/metal4/display_link.h"
#include "xmetal/gpu/metal4/edram_rov.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/gpu/metal4/metalfx_presenter.h"
#include "xmetal/gpu/metal4/pipeline_cache.h"
#include "xmetal/hid/mac_input_system.h"
#include "xmetal/kernel/kernel_state.h"
#include "xmetal/kernel/xex_module.h"
#include "xmetal/kernel/xthread.h"
#include "xmetal/runtime/emulator.h"
#include "xmetal/runtime/telemetry.h"
#include "xmetal/runtime/title_profile.h"
#include "xmetal/vfs/stfs_container_device.h"
#include "xmetal/vfs/virtual_file_system.h"
#include "xmetal/vfs/xcontent_device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <memory>
#include <mutex>
#include <new>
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

struct XMetalEngine {
  static constexpr std::size_t k_frame_ring_capacity = 120U;

  std::unique_ptr<xmetal::runtime::Emulator> emulator;
  std::mutex lifecycle_mutex;
  mutable std::shared_mutex emulator_rw_mutex;

  std::mutex callback_mutex;
  XMetalGuideButtonCallback guide_callback = nullptr;
  void* guide_user_data = nullptr;
  XMetalStateChangeCallback state_callback = nullptr;
  void* state_user_data = nullptr;

  std::thread session_thread;
  std::atomic<XMetalSessionState> session_state{XMETAL_SESSION_IDLE};
  std::atomic<bool> stop_requested{false};

  std::mutex pause_mutex;
  bool is_paused = false;
  std::vector<std::uint32_t> suspended_thread_ids;

  mutable std::mutex meta_mutex;
  std::string last_title_path;
  std::string last_profiles_dir;
  std::string last_patches_dir;
  std::string active_title_name;
  std::string last_error;
  std::uint32_t active_title_id = 0U;
  std::uint32_t active_media_id = 0U;
  std::uint64_t last_compiled_functions = 0U;
  std::uint64_t last_hle_calls_total = 0U;
  std::uint64_t pre_launch_compiled_functions = 0U;

  bool audio_muted = false;
  bool audio_force_stereo = false;
  xmetal::gpu::metal4::UpscalerMode upscaler_mode = xmetal::gpu::metal4::UpscalerMode::kSpatial;
  bool frame_interpolation_enabled = false;
  bool hdr_edr_enabled = true;
  std::uint32_t target_fps = 120U;
  void* attached_metal_layer = nullptr;

  mutable std::mutex frame_ring_mutex;
  mutable std::array<double, k_frame_ring_capacity> frame_times_ms{};
  mutable std::size_t frame_ring_write_idx = 0U;
  mutable std::size_t frame_ring_count = 0U;
  mutable std::uint64_t last_observed_frames = 0U;
  mutable std::uint64_t last_frame_time_ns = 0U;
  mutable double last_fps = 0.0;
  mutable double last_frame_time_ms = 0.0;
};

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

[[nodiscard]] XMetalGuideButtonAction ToBridgeGuideAction(
    xmetal::hid::GuideButtonAction action) noexcept {
  static_assert(static_cast<uint8_t>(xmetal::hid::GuideButtonAction::kUnknown) ==
                static_cast<uint8_t>(XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN));
  static_assert(static_cast<uint8_t>(xmetal::hid::GuideButtonAction::kSystemDefault) ==
                static_cast<uint8_t>(XMETAL_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT));
  static_assert(static_cast<uint8_t>(xmetal::hid::GuideButtonAction::kDeferToApp) ==
                static_cast<uint8_t>(XMETAL_GUIDE_BUTTON_ACTION_DEFER_TO_APP));
  static_assert(static_cast<uint8_t>(xmetal::hid::GuideButtonAction::kDisabled) ==
                static_cast<uint8_t>(XMETAL_GUIDE_BUTTON_ACTION_DISABLED));
  const auto raw = static_cast<uint8_t>(action);
  return (raw <= static_cast<uint8_t>(XMETAL_GUIDE_BUTTON_ACTION_DISABLED))
             ? static_cast<XMetalGuideButtonAction>(raw)
             : XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN;
}

[[nodiscard]] XMetalEdramMode ToBridgeEdramMode(
    xmetal::gpu::metal4::EdramModeOverride mode) noexcept {
  static_assert(static_cast<uint8_t>(xmetal::gpu::metal4::EdramModeOverride::kAuto) ==
                static_cast<uint8_t>(XMETAL_EDRAM_MODE_AUTO));
  static_assert(static_cast<uint8_t>(xmetal::gpu::metal4::EdramModeOverride::kTierA) ==
                static_cast<uint8_t>(XMETAL_EDRAM_MODE_TIER_A));
  static_assert(static_cast<uint8_t>(xmetal::gpu::metal4::EdramModeOverride::kTierB) ==
                static_cast<uint8_t>(XMETAL_EDRAM_MODE_TIER_B));
  const auto raw = static_cast<uint8_t>(mode);
  return (raw <= static_cast<uint8_t>(XMETAL_EDRAM_MODE_TIER_B)) ? static_cast<XMetalEdramMode>(raw)
                                                                 : XMETAL_EDRAM_MODE_AUTO;
}

void CopyCStringBounded(char* dst, std::size_t dst_size, std::string_view src) noexcept {
  if (dst == nullptr || dst_size == 0U) {
    return;
  }
  const std::size_t copy_len = std::min(src.size(), dst_size - 1U);
  if (copy_len > 0U) {
    std::memcpy(dst, src.data(), copy_len);
  }
  dst[copy_len] = '\0';
}

[[nodiscard]] xmetal::runtime::Emulator* ActiveEmulatorLocked(const XMetalEngine* engine) noexcept {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return nullptr;
  }
  return engine->emulator.get();
}

[[nodiscard]] xmetal::hid::MacInputSystem* GetMacInputSystemLocked(
    const XMetalEngine* engine) noexcept {
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  return (emu != nullptr) ? dynamic_cast<xmetal::hid::MacInputSystem*>(emu->input_system())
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

void TransitionSessionState(XMetalEngine* engine, XMetalSessionState new_state) {
  const XMetalSessionState prev =
      engine->session_state.exchange(new_state, std::memory_order_acq_rel);
  if (prev == new_state) {
    return;
  }
  XMetalStateChangeCallback cb = nullptr;
  void* ud = nullptr;
  {
    std::scoped_lock lock(engine->callback_mutex);
    cb = engine->state_callback;
    ud = engine->state_user_data;
  }
  if (cb != nullptr) {
    cb(new_state, ud);
  }
}

void PushFrameTimeSampleLocked(const XMetalEngine* engine, double raw_ms) noexcept {
  const double clamped_ms = std::clamp(raw_ms, 0.05, 10000.0);
  engine->frame_times_ms[engine->frame_ring_write_idx] = clamped_ms;
  engine->frame_ring_write_idx =
      (engine->frame_ring_write_idx + 1U) % XMetalEngine::k_frame_ring_capacity;
  if (engine->frame_ring_count < XMetalEngine::k_frame_ring_capacity) {
    ++engine->frame_ring_count;
  }
  engine->last_frame_time_ms = clamped_ms;

  const std::size_t window = std::min<std::size_t>(engine->frame_ring_count, 16U);
  double sum_ms = 0.0;
  for (std::size_t i = 0U; i < window; ++i) {
    const std::size_t idx =
        (engine->frame_ring_write_idx + XMetalEngine::k_frame_ring_capacity - 1U - i) %
        XMetalEngine::k_frame_ring_capacity;
    sum_ms += engine->frame_times_ms[idx];
  }
  const double avg_ms = sum_ms / static_cast<double>(window);
  engine->last_fps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;
}

void SyncFrameTimingLocked(const XMetalEngine* engine, std::uint64_t current_frames,
                           double display_link_interval_ms) noexcept {
  std::scoped_lock lock(engine->frame_ring_mutex);
  if (current_frames > engine->last_observed_frames) {
    const std::uint64_t now_ns = xmetal::base::QueryHostUptimeNs();
    const std::uint64_t delta_frames = current_frames - engine->last_observed_frames;
    double per_frame_ms = 16.6667;
    if (engine->last_frame_time_ns != 0U && now_ns > engine->last_frame_time_ns) {
      const double elapsed_ms =
          static_cast<double>(now_ns - engine->last_frame_time_ns) / 1'000'000.0;
      per_frame_ms = elapsed_ms / static_cast<double>(delta_frames);
    } else if (display_link_interval_ms > 0.0) {
      per_frame_ms = display_link_interval_ms;
    }
    const std::size_t samples = static_cast<std::size_t>(std::min<std::uint64_t>(delta_frames, 8U));
    for (std::size_t i = 0U; i < samples; ++i) {
      PushFrameTimeSampleLocked(engine, per_frame_ms);
    }
    engine->last_observed_frames = current_frames;
    engine->last_frame_time_ns = now_ns;
  } else if (display_link_interval_ms > 0.0 && engine->frame_ring_count == 0U) {
    PushFrameTimeSampleLocked(engine, display_link_interval_ms);
  }
}

void ResetFrameTimingRing(XMetalEngine* engine) noexcept {
  std::scoped_lock lock(engine->frame_ring_mutex);
  engine->frame_times_ms.fill(0.0);
  engine->frame_ring_write_idx = 0U;
  engine->frame_ring_count = 0U;
  engine->last_observed_frames = 0U;
  engine->last_frame_time_ns = xmetal::base::QueryHostUptimeNs();
  engine->last_fps = 0.0;
  engine->last_frame_time_ms = 0.0;
}

void InstallGuideCallbackOnInputLocked(XMetalEngine* engine) {
  auto* mac_input = GetMacInputSystemLocked(engine);
  if (mac_input == nullptr) {
    return;
  }
  XMetalGuideButtonCallback cb = nullptr;
  {
    std::scoped_lock lock(engine->callback_mutex);
    cb = engine->guide_callback;
  }
  if (cb == nullptr) {
    mac_input->SetGuideButtonCallback(nullptr);
    return;
  }
  mac_input->SetGuideButtonCallback([engine](std::uint32_t user_index, bool pressed) {
    XMetalGuideButtonCallback local_cb = nullptr;
    void* local_ud = nullptr;
    {
      std::scoped_lock lock(engine->callback_mutex);
      local_cb = engine->guide_callback;
      local_ud = engine->guide_user_data;
    }
    if (local_cb != nullptr) {
      local_cb(user_index, pressed ? 1U : 0U, local_ud);
    }
  });
}

void InstallFramePresentCallbackLocked(XMetalEngine* engine) {
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  auto* metal4 =
      (emu != nullptr)
          ? dynamic_cast<xmetal::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system())
          : nullptr;
  if (metal4 != nullptr) {
    metal4->SetFramePresentCallback(
        [engine](std::uint32_t /*width*/, std::uint32_t /*height*/, std::uint64_t swap_count) {
          SyncFrameTimingLocked(engine, swap_count, 0.0);
        });
  }
}

void ReapplyPreferencesLocked(XMetalEngine* engine) {
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return;
  }
  xmetal::gpu::metal4::UpscalerMode upscaler = xmetal::gpu::metal4::UpscalerMode::kSpatial;
  bool frame_interp = false;
  bool hdr_edr = true;
  std::uint32_t target_fps = 120U;
  void* metal_layer = nullptr;
  bool muted = false;
  bool force_stereo = false;
  {
    std::scoped_lock lock(engine->meta_mutex);
    upscaler = engine->upscaler_mode;
    frame_interp = engine->frame_interpolation_enabled;
    hdr_edr = engine->hdr_edr_enabled;
    target_fps = engine->target_fps;
    metal_layer = engine->attached_metal_layer;
    muted = engine->audio_muted;
    force_stereo = engine->audio_force_stereo;
  }
  emu->SetUpscalerMode(upscaler);
  emu->SetFrameInterpolationEnabled(frame_interp);
  emu->SetHdrEdrEnabled(hdr_edr);
  emu->SetTargetFps(target_fps);
  if (metal_layer != nullptr) {
    (void)emu->AttachPresentationLayer(metal_layer);
  }
  if (xmetal::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
    apu->SetMuted(muted);
    apu->SetForceStereo(force_stereo);
  }
  InstallGuideCallbackOnInputLocked(engine);
  InstallFramePresentCallbackLocked(engine);
}

void ResumePausedResourcesLocked(XMetalEngine* engine) {
  std::scoped_lock pause_lock(engine->pause_mutex);
  if (!engine->is_paused) {
    return;
  }
  xmetal::base::SetGuestClockPaused(false);
  if (engine->emulator != nullptr && engine->emulator->IsInitialized()) {
    if (auto* m4 = dynamic_cast<xmetal::gpu::metal4::Metal4GraphicsSystem*>(
            engine->emulator->graphics_system());
        m4 != nullptr && m4->display_link() != nullptr) {
      m4->display_link()->SetPaused(false);
    }
    if (xmetal::apu::IAudioSystem* apu = engine->emulator->audio_system(); apu != nullptr) {
      bool user_muted = false;
      {
        std::scoped_lock meta_lock(engine->meta_mutex);
        user_muted = engine->audio_muted;
      }
      apu->SetMuted(user_muted);
    }
    if (xmetal::kernel::KernelState* ks = engine->emulator->kernel_state(); ks != nullptr) {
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

[[nodiscard]] std::string FindPrimaryXexVfsPath(const xmetal::vfs::VirtualFileSystem& vfs,
                                                const xmetal::vfs::VfsDevice* device) {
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
                                                 const fs::path& profiles_dir,
                                                 XMetalGameMetadata* out_meta,
                                                 std::string* out_error) {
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

  xmetal::kernel::XexKeyRing key_ring;
  (void)key_ring.LoadFromDefaultLocations();

  xmetal::kernel::XexModule xex_mod;
  xmetal::kernel::XexLoadResult load_res{};

  const bool is_direct_xex =
      fs::is_regular_file(pkg_path, ec) && ToLowerAscii(pkg_path.extension().string()) == ".xex";

  if (is_direct_xex) {
    package_format = "xex2";
    load_res = xex_mod.LoadFromHostFile(pkg_path, /*memory=*/nullptr, key_ring);
  } else {
    xmetal::vfs::VirtualFileSystem local_vfs;
    const xmetal::vfs::AutoMountResult mount =
        local_vfs.AutoMountPackage(pkg_path, xmetal::vfs::kCdromDevicePath,
                                   /*host_dir_read_only=*/true);
    if (mount.status != xmetal::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      if (out_error != nullptr) {
        *out_error = "mount_failed:" + std::string(xmetal::vfs::ToString(mount.status));
      }
      return -1;
    }
    package_format = !mount.format_name.empty() ? mount.format_name
                                                : std::string(xmetal::vfs::ToString(mount.format));

    if (const auto* stfs = dynamic_cast<const xmetal::vfs::StfsContainerDevice*>(mount.device);
        stfs != nullptr) {
      fallback_title_id = stfs->header_info().title_id;
      fallback_media_id = stfs->header_info().media_id;
      fallback_title_name = stfs->header_info().display_name;
    } else if (const auto* svod =
                   dynamic_cast<const xmetal::vfs::XContentContainerDevice*>(mount.device);
               svod != nullptr) {
      fallback_title_id = svod->header_info().title_id;
      fallback_title_name = svod->header_info().display_name;
      file_size_bytes += svod->header_info().data_file_combined_size;
    }

    const std::string xex_vfs_path = FindPrimaryXexVfsPath(local_vfs, mount.device);
    if (xex_vfs_path.empty()) {
      if (out_error != nullptr) {
        *out_error = "no_primary_xex_found";
      }
      return -1;
    }
    load_res = xex_mod.LoadFromVfs(xex_vfs_path, local_vfs, /*memory=*/nullptr, key_ring);
  }

  if (!load_res.headers_parsed) {
    if (out_error != nullptr) {
      *out_error = "xex_parse_failed:" + std::string(xmetal::kernel::ToString(load_res.status));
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

  if (!profiles_dir.empty() && title_id != 0U) {
    const xmetal::runtime::TitleProfileLoadResult prof =
        xmetal::runtime::TitleProfile::LoadForTitle(profiles_dir, title_id);
    if (prof.ok) {
      has_profile = true;
      if (!prof.profile.title_name.empty()) {
        title_name = prof.profile.title_name;
      }
      engine_family = ExtractEngineFamilyFromProfile(prof.profile.source_path);
      if (const xmetal::base::CVarValue* mode_val = prof.profile.FindCVar("gpu.edram_mode");
          mode_val != nullptr && std::holds_alternative<std::string>(*mode_val)) {
        default_edram_mode = std::get<std::string>(*mode_val);
      }
    }
  }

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

void StopActiveSessionLocked(XMetalEngine* engine) {
  engine->stop_requested.store(true, std::memory_order_release);

  const XMetalSessionState cur = engine->session_state.load(std::memory_order_acquire);
  if (cur == XMETAL_SESSION_LOADING || cur == XMETAL_SESSION_RUNNING ||
      cur == XMETAL_SESSION_PAUSED) {
    TransitionSessionState(engine, XMETAL_SESSION_STOPPING);
  }

  {
    std::shared_lock emu_lock(engine->emulator_rw_mutex);
    ResumePausedResourcesLocked(engine);
    if (engine->emulator != nullptr && engine->emulator->IsInitialized() &&
        engine->emulator->kernel_state() != nullptr) {
      engine->emulator->kernel_state()->RequestTitleTermination(0U);
    }
  }

  if (engine->session_thread.joinable()) {
    engine->session_thread.join();
  }

  xmetal::base::SetGuestClockPaused(false);
  engine->stop_requested.store(false, std::memory_order_release);
  TransitionSessionState(engine, XMETAL_SESSION_IDLE);
}

void RunTitleSession(XMetalEngine* engine) {
  fs::path title_path;
  fs::path profiles_dir;
  fs::path patches_dir;
  {
    std::scoped_lock lock(engine->meta_mutex);
    title_path = engine->last_title_path;
    profiles_dir = engine->last_profiles_dir;
    patches_dir = engine->last_patches_dir;
  }

  XMetalGameMetadata meta{};
  std::string inspect_err;
  if (InspectGamePackageInternal(title_path, profiles_dir, &meta, &inspect_err) != 0) {
    {
      std::scoped_lock lock(engine->meta_mutex);
      engine->last_error = inspect_err;
    }
    TransitionSessionState(engine, XMETAL_SESSION_FAULTED);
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
    TransitionSessionState(engine, XMETAL_SESSION_IDLE);
    return;
  }

  {
    std::unique_lock emu_lock(engine->emulator_rw_mutex);
    xmetal::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kMetal4;
    cfg.audio_backend = xmetal::runtime::AudioBackendKind::kAuhal;
    cfg.input_backend = xmetal::runtime::InputBackendKind::kGameController;
    cfg.profiles_dir = std::move(profiles_dir);
    cfg.patches_dir = std::move(patches_dir);
    cfg.enable_vblank_thread = true;
    cfg.enable_audio_pump = true;
    cfg.enable_aot_cache = true;

    if (!engine->emulator->Initialize(cfg)) {
      {
        std::scoped_lock meta_lock(engine->meta_mutex);
        engine->last_error = "emulator_initialize_failed";
      }
      TransitionSessionState(engine, XMETAL_SESSION_FAULTED);
      return;
    }

    ReapplyPreferencesLocked(engine);
    const std::uint64_t pre_compiled =
        (engine->emulator->a64_backend() != nullptr)
            ? engine->emulator->a64_backend()->stats().functions_compiled
            : 0ULL;
    {
      std::scoped_lock meta_lock(engine->meta_mutex);
      engine->pre_launch_compiled_functions = pre_compiled;
    }
  }

  if (engine->stop_requested.load(std::memory_order_acquire)) {
    TransitionSessionState(engine, XMETAL_SESSION_IDLE);
    return;
  }

  ResetFrameTimingRing(engine);
  TransitionSessionState(engine, XMETAL_SESSION_RUNNING);

  xmetal::runtime::BootReport report{};
  {
    std::shared_lock emu_lock(engine->emulator_rw_mutex);
    if (engine->stop_requested.load(std::memory_order_acquire)) {
      TransitionSessionState(engine, XMETAL_SESSION_IDLE);
      return;
    }
    report = engine->emulator->LaunchTitle(title_path, /*run_timeout_ms=*/0U);
    ResumePausedResourcesLocked(engine);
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
  TransitionSessionState(engine, faulted ? XMETAL_SESSION_FAULTED : XMETAL_SESSION_IDLE);
}

[[nodiscard]] int32_t StartTitleSessionLocked(XMetalEngine* engine, const fs::path& title_path,
                                              const fs::path& profiles_dir,
                                              const fs::path& patches_dir) {
  std::error_code ec;
  if (title_path.empty() || !fs::exists(title_path, ec)) {
    std::scoped_lock lock(engine->meta_mutex);
    engine->last_error = "path_not_found";
    return -1;
  }

  StopActiveSessionLocked(engine);

  {
    std::scoped_lock lock(engine->meta_mutex);
    engine->last_title_path = title_path.string();
    engine->last_profiles_dir = profiles_dir.string();
    engine->last_patches_dir = patches_dir.string();
    engine->active_title_id = 0U;
    engine->active_media_id = 0U;
    engine->active_title_name.clear();
    engine->last_error.clear();
    engine->last_compiled_functions = 0U;
    engine->last_hle_calls_total = 0U;
  }

  ResetFrameTimingRing(engine);
  engine->stop_requested.store(false, std::memory_order_release);
  TransitionSessionState(engine, XMETAL_SESSION_LOADING);

  engine->session_thread =
      xmetal::base::SpawnThread(xmetal::base::ThreadRole::kGuestCpu, "xmetal-session",
                                [engine]() { RunTitleSession(engine); });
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

}  // namespace

extern "C" {

const char* xmetal_version_string(void) {
  return xmetal::base::VersionString();
}

const char* xmetal_build_config_string(void) {
  return xmetal::base::BuildConfigString();
}

uint32_t xmetal_module_count(void) {
  return static_cast<uint32_t>(xmetal::runtime::Emulator::LinkedModuleCount() + 1U);
}

int32_t xmetal_query_host_telemetry(XMetalHostTelemetry* out_telemetry) {
  if (out_telemetry == nullptr) {
    return -1;
  }

  const xmetal::base::HostTelemetry host = xmetal::base::QueryHostTelemetry();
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
  std::memcpy(out_telemetry->cpu_brand, host.cpu_brand.data(), sizeof(out_telemetry->cpu_brand));
  out_telemetry->cpu_brand[sizeof(out_telemetry->cpu_brand) - 1U] = '\0';

  return 0;
}

XMetalEngine* xmetal_engine_create(void) {
  xmetal::gpu::metal4::RegisterEdramModeCVar();

  auto emulator = std::make_unique<xmetal::runtime::Emulator>();
  xmetal::runtime::EmulatorConfig cfg{};
  cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kMetal4;
  cfg.audio_backend = xmetal::runtime::AudioBackendKind::kAuhal;
  cfg.input_backend = xmetal::runtime::InputBackendKind::kGameController;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  if (!emulator->Initialize(cfg)) {
    return nullptr;
  }

  auto* engine = new (std::nothrow) XMetalEngine{};
  if (engine == nullptr) {
    emulator->Shutdown();
    return nullptr;
  }
  engine->emulator = std::move(emulator);
  InstallFramePresentCallbackLocked(engine);
  return engine;
}

void xmetal_engine_destroy(XMetalEngine* engine) {
  if (engine == nullptr) {
    return;
  }

  {
    std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
    {
      std::scoped_lock cb_lock(engine->callback_mutex);
      engine->guide_callback = nullptr;
      engine->guide_user_data = nullptr;
      engine->state_callback = nullptr;
      engine->state_user_data = nullptr;
    }
    StopActiveSessionLocked(engine);
    std::unique_lock emu_lock(engine->emulator_rw_mutex);
    if (auto* mac_input = GetMacInputSystemLocked(engine); mac_input != nullptr) {
      mac_input->SetGuideButtonCallback(nullptr);
    }
    if (engine->emulator != nullptr) {
      if (auto* m4 = dynamic_cast<xmetal::gpu::metal4::Metal4GraphicsSystem*>(
              engine->emulator->graphics_system());
          m4 != nullptr) {
        m4->SetFramePresentCallback(nullptr);
      }
      engine->emulator->Shutdown();
      engine->emulator.reset();
    }
  }
  delete engine;
}

int32_t xmetal_engine_get_audio_telemetry(const XMetalEngine* engine,
                                          XMetalAudioTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  const xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  const xmetal::apu::IAudioSystem* apu = (emu != nullptr) ? emu->audio_system() : nullptr;
  if (apu == nullptr) {
    return -1;
  }

  const xmetal::apu::AudioTelemetry t = apu->CaptureTelemetry();
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));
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

int32_t xmetal_engine_get_input_telemetry(const XMetalEngine* engine,
                                          XMetalInputTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  const auto* mac_input = GetMacInputSystemLocked(engine);
  if (mac_input == nullptr) {
    return -1;
  }

  const xmetal::hid::InputLatencyStats lat = mac_input->GetLatencyStats();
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

int32_t xmetal_engine_get_controller_info(const XMetalEngine* engine, uint32_t user_index,
                                          XMetalControllerInfo* out_info) {
  if (engine == nullptr || out_info == nullptr || user_index >= xmetal::hid::max_input_users) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  const auto* mac_input = GetMacInputSystemLocked(engine);
  if (mac_input == nullptr) {
    return -1;
  }

  const xmetal::hid::ConnectedControllerInfo info = mac_input->GetControllerInfo(user_index);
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

int32_t xmetal_engine_set_audio_muted(XMetalEngine* engine, uint8_t muted) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  xmetal::apu::IAudioSystem* apu = (emu != nullptr) ? emu->audio_system() : nullptr;
  if (apu == nullptr) {
    return -1;
  }
  const bool want_muted = (muted != 0U);
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->audio_muted = want_muted;
  }
  bool paused = false;
  {
    std::scoped_lock pause_lock(engine->pause_mutex);
    paused = engine->is_paused;
  }
  apu->SetMuted(want_muted || paused);
  return 0;
}

int32_t xmetal_engine_set_audio_force_stereo(XMetalEngine* engine, uint8_t force_stereo) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  xmetal::apu::IAudioSystem* apu = (emu != nullptr) ? emu->audio_system() : nullptr;
  if (apu == nullptr) {
    return -1;
  }
  const bool want_stereo = (force_stereo != 0U);
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->audio_force_stereo = want_stereo;
  }
  apu->SetForceStereo(want_stereo);
  return 0;
}

XMetalGuideButtonAction xmetal_engine_query_guide_button_action(const XMetalEngine* engine) {
  if (engine == nullptr) {
    return XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  const auto* mac_input = GetMacInputSystemLocked(engine);
  if (mac_input == nullptr) {
    return XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN;
  }
  return ToBridgeGuideAction(mac_input->QueryGuideButtonSetting());
}

int32_t xmetal_engine_open_guide_button_settings(const XMetalEngine* engine, char* error_buffer,
                                                 uint32_t error_buffer_size) {
  if (error_buffer != nullptr && error_buffer_size > 0U) {
    error_buffer[0] = '\0';
  }
  if (engine == nullptr) {
    CopyCStringBounded(error_buffer, error_buffer_size, "XMetalEngine is not initialized");
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  const auto* mac_input = GetMacInputSystemLocked(engine);
  if (mac_input == nullptr) {
    CopyCStringBounded(error_buffer, error_buffer_size, "XMetalEngine is not initialized");
    return -1;
  }

  std::string err;
  const bool ok = mac_input->OpenGuideButtonSettings(&err);
  if (!ok && !err.empty()) {
    CopyCStringBounded(error_buffer, error_buffer_size, err);
  }
  return ok ? 0 : -1;
}

int32_t xmetal_engine_set_keyboard_key(XMetalEngine* engine, uint16_t mac_key_code,
                                       uint8_t pressed) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  auto* mac_input = GetMacInputSystemLocked(engine);
  if (mac_input == nullptr) {
    return -1;
  }
  (void)mac_input->SetKeyState(mac_key_code, pressed != 0U);
  return 0;
}

int32_t xmetal_engine_set_guide_button_callback(XMetalEngine* engine,
                                                XMetalGuideButtonCallback callback,
                                                void* user_data) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  if (GetMacInputSystemLocked(engine) == nullptr) {
    return -1;
  }
  {
    std::scoped_lock lock(engine->callback_mutex);
    engine->guide_callback = callback;
    engine->guide_user_data = user_data;
  }
  InstallGuideCallbackOnInputLocked(engine);
  return 0;
}

int32_t xmetal_engine_get_performance_telemetry(const XMetalEngine* engine,
                                                XMetalPerformanceTelemetry* out_telemetry) {
  if (engine == nullptr || out_telemetry == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  const xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }

  const xmetal::runtime::TelemetrySnapshot snap = emu->CaptureTelemetry();
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));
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
  return 0;
}

int32_t xmetal_engine_set_upscaler_mode(XMetalEngine* engine, XMetalUpscalerMode mode) {
  if (engine == nullptr) {
    return -1;
  }
  xmetal::gpu::metal4::UpscalerMode cpp_mode = xmetal::gpu::metal4::UpscalerMode::kSpatial;
  switch (mode) {
    case XMETAL_UPSCALER_MODE_NONE:
      cpp_mode = xmetal::gpu::metal4::UpscalerMode::kNone;
      break;
    case XMETAL_UPSCALER_MODE_SPATIAL:
      cpp_mode = xmetal::gpu::metal4::UpscalerMode::kSpatial;
      break;
    case XMETAL_UPSCALER_MODE_TEMPORAL:
      cpp_mode = xmetal::gpu::metal4::UpscalerMode::kTemporal;
      break;
    default:
      return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->upscaler_mode = cpp_mode;
  }
  emu->SetUpscalerMode(cpp_mode);
  return 0;
}

int32_t xmetal_engine_set_frame_interpolation(XMetalEngine* engine, uint8_t enabled) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->frame_interpolation_enabled = flag;
  }
  emu->SetFrameInterpolationEnabled(flag);
  return 0;
}

int32_t xmetal_engine_set_hdr_edr(XMetalEngine* engine, uint8_t enabled) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->hdr_edr_enabled = flag;
  }
  emu->SetHdrEdrEnabled(flag);
  return 0;
}

int32_t xmetal_engine_set_target_fps(XMetalEngine* engine, uint32_t target_fps) {
  if (engine == nullptr || target_fps > 240U) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->target_fps = target_fps;
  }
  emu->SetTargetFps(target_fps);
  return 0;
}

int32_t xmetal_engine_attach_metal_layer(XMetalEngine* engine, void* ca_metal_layer) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }
  const bool ok = emu->AttachPresentationLayer(ca_metal_layer);
  if (ok) {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->attached_metal_layer = ca_metal_layer;
  }
  return ok ? 0 : -1;
}

int32_t xmetal_engine_detach_metal_layer(XMetalEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  xmetal::runtime::Emulator* emu = ActiveEmulatorLocked(engine);
  if (emu == nullptr) {
    return -1;
  }
  emu->DetachPresentationLayer();
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->attached_metal_layer = nullptr;
  }
  return 0;
}

int32_t xmetal_inspect_game_package(const char* path, const char* profiles_dir,
                                    XMetalGameMetadata* out_meta) {
  if (out_meta == nullptr) {
    return -1;
  }
  if (path == nullptr || path[0] == '\0') {
    std::memset(out_meta, 0, sizeof(*out_meta));
    return -1;
  }
  const fs::path prof_path =
      (profiles_dir != nullptr && profiles_dir[0] != '\0') ? fs::path(profiles_dir) : fs::path{};
  return InspectGamePackageInternal(fs::path(path), prof_path, out_meta, nullptr);
}

int32_t xmetal_engine_launch_title_async(XMetalEngine* engine, const char* path,
                                         const char* profiles_dir, const char* patches_dir) {
  if (engine == nullptr || path == nullptr || path[0] == '\0') {
    return -1;
  }
  const fs::path prof_path =
      (profiles_dir != nullptr && profiles_dir[0] != '\0') ? fs::path(profiles_dir) : fs::path{};
  const fs::path patch_path =
      (patches_dir != nullptr && patches_dir[0] != '\0') ? fs::path(patches_dir) : fs::path{};

  std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
  return StartTitleSessionLocked(engine, fs::path(path), prof_path, patch_path);
}

int32_t xmetal_engine_pause(XMetalEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  const XMetalSessionState cur = engine->session_state.load(std::memory_order_acquire);
  if (cur == XMETAL_SESSION_PAUSED) {
    return 0;
  }
  if (cur != XMETAL_SESSION_RUNNING) {
    return -1;
  }

  std::shared_lock emu_lock(engine->emulator_rw_mutex);
  {
    std::scoped_lock pause_lock(engine->pause_mutex);
    if (engine->session_state.load(std::memory_order_acquire) != XMETAL_SESSION_RUNNING) {
      return -1;
    }
    engine->suspended_thread_ids.clear();
    if (engine->emulator != nullptr && engine->emulator->IsInitialized()) {
      if (xmetal::kernel::KernelState* ks = engine->emulator->kernel_state(); ks != nullptr) {
        const auto threads = ks->GetAllThreads();
        for (const auto& thread : threads) {
          if (thread && !thread->is_terminated()) {
            (void)thread->Suspend();
            engine->suspended_thread_ids.push_back(thread->thread_id());
          }
        }
      }
      if (auto* m4 = dynamic_cast<xmetal::gpu::metal4::Metal4GraphicsSystem*>(
              engine->emulator->graphics_system());
          m4 != nullptr && m4->display_link() != nullptr) {
        m4->display_link()->SetPaused(true);
      }
      if (xmetal::apu::IAudioSystem* apu = engine->emulator->audio_system(); apu != nullptr) {
        apu->SetMuted(true);
      }
    }
    xmetal::base::SetGuestClockPaused(true);
    engine->is_paused = true;
  }
  TransitionSessionState(engine, XMETAL_SESSION_PAUSED);
  return 0;
}

int32_t xmetal_engine_resume(XMetalEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  const XMetalSessionState cur = engine->session_state.load(std::memory_order_acquire);
  if (cur == XMETAL_SESSION_RUNNING) {
    return 0;
  }
  if (cur != XMETAL_SESSION_PAUSED) {
    return -1;
  }

  {
    std::shared_lock emu_lock(engine->emulator_rw_mutex);
    ResumePausedResourcesLocked(engine);
  }
  TransitionSessionState(engine, XMETAL_SESSION_RUNNING);
  return 0;
}

int32_t xmetal_engine_reset(XMetalEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
  fs::path title_path;
  fs::path profiles_dir;
  fs::path patches_dir;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    title_path = engine->last_title_path;
    profiles_dir = engine->last_profiles_dir;
    patches_dir = engine->last_patches_dir;
  }
  if (title_path.empty()) {
    return -1;
  }
  return StartTitleSessionLocked(engine, title_path, profiles_dir, patches_dir);
}

int32_t xmetal_engine_stop(XMetalEngine* engine) {
  if (engine == nullptr) {
    return -1;
  }
  std::scoped_lock lifecycle_lock(engine->lifecycle_mutex);
  StopActiveSessionLocked(engine);
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->active_title_id = 0U;
    engine->active_media_id = 0U;
    engine->active_title_name.clear();
  }
  return 0;
}

XMetalSessionState xmetal_engine_get_session_state(const XMetalEngine* engine) {
  if (engine == nullptr) {
    return XMETAL_SESSION_IDLE;
  }
  return engine->session_state.load(std::memory_order_acquire);
}

int32_t xmetal_engine_get_runtime_snapshot(const XMetalEngine* engine,
                                           XMetalRuntimeSnapshot* out_snapshot) {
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
  {
    std::shared_lock emu_lock(engine->emulator_rw_mutex);
    if (engine->emulator != nullptr && engine->emulator->IsInitialized()) {
      const xmetal::runtime::TelemetrySnapshot snap = engine->emulator->CaptureTelemetry();
      if (snap.title_id != 0U && out_snapshot->active_title_id == 0U) {
        out_snapshot->active_title_id = snap.title_id;
      }
      if (snap.media_id != 0U && out_snapshot->active_media_id == 0U) {
        out_snapshot->active_media_id = snap.media_id;
      }
      out_snapshot->active_threads = snap.guest_threads_active;
      if (const xmetal::kernel::KernelState* ks = engine->emulator->kernel_state(); ks != nullptr) {
        out_snapshot->active_threads = static_cast<uint32_t>(ks->ActiveThreadCount());
        out_snapshot->hle_calls_total =
            std::max(out_snapshot->hle_calls_total, ks->hle_dispatcher().TotalDispatchedCalls());
      }
      if (const xmetal::cpu::a64::A64Backend* a64 = engine->emulator->a64_backend();
          a64 != nullptr) {
        const std::uint64_t total_compiled = a64->stats().functions_compiled;
        const std::uint64_t session_compiled =
            (total_compiled >= pre_compiled) ? (total_compiled - pre_compiled) : total_compiled;
        out_snapshot->compiled_functions =
            std::max(out_snapshot->compiled_functions, session_compiled);
      }
      observed_frames = snap.swap_count;
      dl_interval_ms = snap.display_link_frame_interval_ms;
      if (const auto* m4 = dynamic_cast<const xmetal::gpu::metal4::Metal4GraphicsSystem*>(
              engine->emulator->graphics_system());
          m4 != nullptr) {
        const xmetal::gpu::metal4::Metal4GraphicsStats gs = m4->Stats();
        out_snapshot->gpu_draws = gs.draws_executed;
        out_snapshot->tier_a_passes = gs.tier_a_passes;
        out_snapshot->tier_b_passes = gs.tier_b_passes;
        out_snapshot->memexport_draws = gs.memexport_draws;
        observed_frames =
            std::max({observed_frames, gs.swaps_committed, gs.display_link.frames_presented});
      }
    }
  }

  SyncFrameTimingLocked(engine, observed_frames, dl_interval_ms);
  out_snapshot->frame_count = observed_frames;
  {
    std::scoped_lock ring_lock(engine->frame_ring_mutex);
    out_snapshot->fps = engine->last_fps;
    out_snapshot->frame_time_ms = engine->last_frame_time_ms;
  }
  return 0;
}

int32_t xmetal_engine_set_state_change_callback(XMetalEngine* engine,
                                                XMetalStateChangeCallback callback,
                                                void* user_data) {
  if (engine == nullptr) {
    return -1;
  }
  std::scoped_lock lock(engine->callback_mutex);
  engine->state_callback = callback;
  engine->state_user_data = user_data;
  return 0;
}

int32_t xmetal_engine_set_edram_mode(XMetalEngine* engine, XMetalEdramMode mode) {
  if (engine == nullptr) {
    return -1;
  }
  xmetal::gpu::metal4::EdramModeOverride cpp_mode = xmetal::gpu::metal4::EdramModeOverride::kAuto;
  switch (mode) {
    case XMETAL_EDRAM_MODE_AUTO:
      cpp_mode = xmetal::gpu::metal4::EdramModeOverride::kAuto;
      break;
    case XMETAL_EDRAM_MODE_TIER_A:
      cpp_mode = xmetal::gpu::metal4::EdramModeOverride::kTierA;
      break;
    case XMETAL_EDRAM_MODE_TIER_B:
      cpp_mode = xmetal::gpu::metal4::EdramModeOverride::kTierB;
      break;
    default:
      return -1;
  }
  xmetal::gpu::metal4::RegisterEdramModeCVar();
  const std::string mode_str(xmetal::gpu::metal4::EdramModeOverrideName(cpp_mode));
  return xmetal::base::CVarRegistry::Instance().Set<std::string>(
             "gpu.edram_mode", mode_str, xmetal::base::CVarSource::kRuntimeOverride)
             ? 0
             : -1;
}

XMetalEdramMode xmetal_engine_get_edram_mode(const XMetalEngine* engine) {
  if (engine == nullptr) {
    return XMETAL_EDRAM_MODE_AUTO;
  }
  return ToBridgeEdramMode(xmetal::gpu::metal4::GetConfiguredEdramModeOverride());
}

int32_t xmetal_engine_read_profile_toml(const char* profiles_dir, uint32_t title_id, char* out_buf,
                                        uint32_t buf_size) {
  if (profiles_dir == nullptr || profiles_dir[0] == '\0' || title_id == 0U || out_buf == nullptr ||
      buf_size == 0U) {
    return -1;
  }
  out_buf[0] = '\0';

  const fs::path dir(profiles_dir);
  const std::string upper_hex = xmetal::runtime::TitleProfile::FormatTitleId(title_id);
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

int32_t xmetal_engine_write_profile_toml(const char* profiles_dir, uint32_t title_id,
                                         const char* toml_utf8) {
  if (profiles_dir == nullptr || profiles_dir[0] == '\0' || title_id == 0U ||
      toml_utf8 == nullptr) {
    return -1;
  }

  const xmetal::runtime::TitleProfileLoadResult parsed =
      xmetal::runtime::TitleProfile::ParseFromString(toml_utf8);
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

  const std::string hex = xmetal::runtime::TitleProfile::FormatTitleId(title_id);
  const fs::path final_path = dir / (hex + ".toml");
  const fs::path tmp_path = dir / (hex + ".toml.tmp." + std::to_string(::getpid()));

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

int32_t xmetal_engine_copy_frame_times(const XMetalEngine* engine, double* out_ms_ring,
                                       uint32_t max_count, uint32_t* out_written) {
  if (engine == nullptr || out_ms_ring == nullptr || out_written == nullptr) {
    return -1;
  }
  *out_written = 0U;
  if (max_count == 0U) {
    return 0;
  }

  std::scoped_lock lock(engine->frame_ring_mutex);
  const std::size_t to_copy = std::min<std::size_t>(max_count, engine->frame_ring_count);
  const std::size_t oldest_idx =
      (engine->frame_ring_write_idx + XMetalEngine::k_frame_ring_capacity - to_copy) %
      XMetalEngine::k_frame_ring_capacity;
  for (std::size_t i = 0U; i < to_copy; ++i) {
    out_ms_ring[i] = engine->frame_times_ms[(oldest_idx + i) % XMetalEngine::k_frame_ring_capacity];
  }
  *out_written = static_cast<uint32_t>(to_copy);
  return 0;
}

int32_t xmetal_engine_clear_caches(XMetalEngine* engine, uint8_t clear_aot, uint8_t clear_shaders) {
  if (engine == nullptr) {
    return -1;
  }
  if (clear_aot == 0U && clear_shaders == 0U) {
    return 0;
  }

  fs::path aot_dir;
  fs::path shader_dir;
  {
    std::shared_lock emu_lock(engine->emulator_rw_mutex);
    if (clear_aot != 0U) {
      if (engine->emulator != nullptr && !engine->emulator->config().aot_cache_dir.empty()) {
        aot_dir = engine->emulator->config().aot_cache_dir;
      } else {
        aot_dir = xmetal::cpu::aot::DefaultCacheDirectory();
      }
      if (engine->emulator != nullptr && engine->emulator->aot_cache() != nullptr &&
          engine->emulator->aot_cache()->IsInitialized()) {
        engine->emulator->aot_cache()->WaitForBackgroundIdle();
      }
    }
    if (clear_shaders != 0U) {
      const fs::path explicit_shader =
          (engine->emulator != nullptr) ? engine->emulator->config().shader_cache_dir : fs::path{};
      shader_dir = xmetal::gpu::metal4::ResolveShaderCacheDirectory(explicit_shader);
      if (engine->emulator != nullptr) {
        if (auto* m4 = dynamic_cast<xmetal::gpu::metal4::Metal4GraphicsSystem*>(
                engine->emulator->graphics_system());
            m4 != nullptr && m4->pipeline_cache() != nullptr) {
          m4->pipeline_cache()->CloseTitleArchive(/*flush_before_close=*/false);
        }
      }
    }
  }

  if (clear_aot != 0U) {
    RemoveMatchingCacheFiles(aot_dir, ".xmaot");
  }
  if (clear_shaders != 0U) {
    RemoveMatchingCacheFiles(shader_dir, ".mtl4archive");
  }
  return 0;
}

}  // extern "C"
