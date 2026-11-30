// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/bridge/xmetal_bridge.h"

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/host_telemetry.h"
#include "xmetal/base/version.h"
#include "xmetal/gpu/metal4/metalfx_presenter.h"
#include "xmetal/hid/mac_input_system.h"
#include "xmetal/runtime/emulator.h"
#include "xmetal/runtime/telemetry.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>

struct XMetalEngine {
  std::unique_ptr<xmetal::runtime::Emulator> emulator;
  std::mutex callback_mutex;
  XMetalGuideButtonCallback guide_callback = nullptr;
  void* guide_user_data = nullptr;
};

namespace {

[[nodiscard]] XMetalGuideButtonAction ToBridgeGuideAction(
    xmetal::hid::GuideButtonAction action) noexcept {
  switch (action) {
    case xmetal::hid::GuideButtonAction::kSystemDefault:
      return XMETAL_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT;
    case xmetal::hid::GuideButtonAction::kDeferToApp:
      return XMETAL_GUIDE_BUTTON_ACTION_DEFER_TO_APP;
    case xmetal::hid::GuideButtonAction::kDisabled:
      return XMETAL_GUIDE_BUTTON_ACTION_DISABLED;
    case xmetal::hid::GuideButtonAction::kUnknown:
      return XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN;
  }
  return XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN;
}

void CopyCStringBounded(char* dst, std::size_t dst_size, const std::string& src) noexcept {
  if (dst == nullptr || dst_size == 0U) {
    return;
  }
  const std::size_t copy_len = std::min(src.size(), dst_size - 1U);
  if (copy_len > 0U) {
    std::memcpy(dst, src.data(), copy_len);
  }
  dst[copy_len] = '\0';
}

[[nodiscard]] xmetal::hid::MacInputSystem* GetMacInputSystem(const XMetalEngine* engine) noexcept {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return nullptr;
  }
  return dynamic_cast<xmetal::hid::MacInputSystem*>(engine->emulator->input_system());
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
  auto emulator = std::make_unique<xmetal::runtime::Emulator>();
  xmetal::runtime::EmulatorConfig cfg{};
  cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kMetal4;
  cfg.audio_backend = xmetal::runtime::AudioBackendKind::kAuhal;
  cfg.input_backend = xmetal::runtime::InputBackendKind::kGameController;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  if (!emulator->Initialize(cfg)) {
    cfg.gpu_backend = xmetal::runtime::GpuBackendKind::kNull;
    if (!emulator->Initialize(cfg)) {
      return nullptr;
    }
  }

  auto* engine = new (std::nothrow) XMetalEngine{};
  if (engine == nullptr) {
    emulator->Shutdown();
    return nullptr;
  }
  engine->emulator = std::move(emulator);
  return engine;
}

void xmetal_engine_destroy(XMetalEngine* engine) {
  if (engine == nullptr) {
    return;
  }
  if (auto* mac_input = GetMacInputSystem(engine); mac_input != nullptr) {
    mac_input->SetGuideButtonCallback(nullptr);
  }
  {
    std::scoped_lock lock(engine->callback_mutex);
    engine->guide_callback = nullptr;
    engine->guide_user_data = nullptr;
  }
  if (engine->emulator != nullptr) {
    engine->emulator->Shutdown();
  }
  delete engine;
}

int32_t xmetal_engine_get_audio_telemetry(const XMetalEngine* engine,
                                          XMetalAudioTelemetry* out_telemetry) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized() ||
      out_telemetry == nullptr) {
    return -1;
  }
  const xmetal::apu::IAudioSystem* apu = engine->emulator->audio_system();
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
  if (out_telemetry == nullptr) {
    return -1;
  }
  const auto* mac_input = GetMacInputSystem(engine);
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
  if (out_info == nullptr || user_index >= xmetal::hid::max_input_users) {
    return -1;
  }
  const auto* mac_input = GetMacInputSystem(engine);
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
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  xmetal::apu::IAudioSystem* apu = engine->emulator->audio_system();
  if (apu == nullptr) {
    return -1;
  }
  apu->SetMuted(muted != 0U);
  return 0;
}

int32_t xmetal_engine_set_audio_force_stereo(XMetalEngine* engine, uint8_t force_stereo) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  xmetal::apu::IAudioSystem* apu = engine->emulator->audio_system();
  if (apu == nullptr) {
    return -1;
  }
  apu->SetForceStereo(force_stereo != 0U);
  return 0;
}

XMetalGuideButtonAction xmetal_engine_query_guide_button_action(const XMetalEngine* engine) {
  const auto* mac_input = GetMacInputSystem(engine);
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
  const auto* mac_input = GetMacInputSystem(engine);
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
  auto* mac_input = GetMacInputSystem(engine);
  if (mac_input == nullptr) {
    return -1;
  }
  (void)mac_input->SetKeyState(mac_key_code, pressed != 0U);
  return 0;
}

int32_t xmetal_engine_set_guide_button_callback(XMetalEngine* engine,
                                                XMetalGuideButtonCallback callback,
                                                void* user_data) {
  auto* mac_input = GetMacInputSystem(engine);
  if (mac_input == nullptr) {
    return -1;
  }

  {
    std::scoped_lock lock(engine->callback_mutex);
    engine->guide_callback = callback;
    engine->guide_user_data = user_data;
  }

  if (callback == nullptr) {
    mac_input->SetGuideButtonCallback(nullptr);
    return 0;
  }

  mac_input->SetGuideButtonCallback([engine](std::uint32_t user_index, bool pressed) {
    XMetalGuideButtonCallback cb = nullptr;
    void* ud = nullptr;
    {
      std::scoped_lock lock(engine->callback_mutex);
      cb = engine->guide_callback;
      ud = engine->guide_user_data;
    }
    if (cb != nullptr) {
      cb(user_index, pressed ? 1U : 0U, ud);
    }
  });
  return 0;
}

int32_t xmetal_engine_get_performance_telemetry(const XMetalEngine* engine,
                                                XMetalPerformanceTelemetry* out_telemetry) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized() ||
      out_telemetry == nullptr) {
    return -1;
  }

  const xmetal::runtime::TelemetrySnapshot snap = engine->emulator->CaptureTelemetry();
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
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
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
  engine->emulator->SetUpscalerMode(cpp_mode);
  return 0;
}

int32_t xmetal_engine_set_frame_interpolation(XMetalEngine* engine, uint8_t enabled) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  engine->emulator->SetFrameInterpolationEnabled(enabled != 0U);
  return 0;
}

int32_t xmetal_engine_set_hdr_edr(XMetalEngine* engine, uint8_t enabled) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  engine->emulator->SetHdrEdrEnabled(enabled != 0U);
  return 0;
}

int32_t xmetal_engine_set_target_fps(XMetalEngine* engine, uint32_t target_fps) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  if (target_fps > 240U) {
    return -1;
  }
  engine->emulator->SetTargetFps(target_fps);
  return 0;
}

int32_t xmetal_engine_attach_metal_layer(XMetalEngine* engine, void* ca_metal_layer) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  return engine->emulator->AttachPresentationLayer(ca_metal_layer) ? 0 : -1;
}

int32_t xmetal_engine_detach_metal_layer(XMetalEngine* engine) {
  if (engine == nullptr || engine->emulator == nullptr || !engine->emulator->IsInitialized()) {
    return -1;
  }
  engine->emulator->DetachPresentationLayer();
  return 0;
}

}  // extern "C"
