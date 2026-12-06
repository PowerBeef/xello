// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_audio_system.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/aot/aot_cache_manager.h"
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
#include "xello/memory/memory.h"
#include "xello/net/mac_network_system.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"

#include "bridge_internal.h"

#include <CoreFoundation/CoreFoundation.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>

namespace xello::bridge::detail {

namespace {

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

void SyncHidDeadzonesToLiveOrIdle(XelloEngine* engine) {
  if (const auto emu = AcquireEmulator(engine); emu != nullptr && emu->IsInitialized()) {
    emu->SyncRuntimeCVarsToSubsystems();
    return;
  }
  std::shared_ptr<xello::hid::MacInputSystem> idle;
  {
    std::scoped_lock lock(engine->idle_input_mutex);
    idle = engine->idle_input;
  }
  if (idle != nullptr) {
    ApplyDeadzonesToMacInput(idle.get());
  }
}

}  // namespace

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

bool QueryNeuralOpticalFlowCVar() noexcept {
  try {
    RegisterNeuralOpticalFlowCVar();
    return xello::base::CVarRegistry::Instance()
        .Get<bool>("gpu.neural_optical_flow")
        .value_or(false);
  } catch (...) {
    return false;
  }
}

std::uint32_t QueryResolutionScaleCVar() noexcept {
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

std::uint32_t QueryLeftDeadzoneCVar() noexcept {
  try {
    xello::hid::EnsureHidCVarsRegistered();
    if (const auto val =
            xello::base::CVarRegistry::Instance().Get<std::int64_t>("hid.left_deadzone");
        val.has_value()) {
      return static_cast<std::uint32_t>(
          std::clamp<std::int64_t>(*val, 0, static_cast<std::int64_t>(k_max_stick_deadzone)));
    }
    return 0U;
  } catch (...) {
    return 0U;
  }
}

std::uint32_t QueryRightDeadzoneCVar() noexcept {
  try {
    xello::hid::EnsureHidCVarsRegistered();
    if (const auto val =
            xello::base::CVarRegistry::Instance().Get<std::int64_t>("hid.right_deadzone");
        val.has_value()) {
      return static_cast<std::uint32_t>(
          std::clamp<std::int64_t>(*val, 0, static_cast<std::int64_t>(k_max_stick_deadzone)));
    }
    return 0U;
  } catch (...) {
    return 0U;
  }
}

std::uint32_t QueryTriggerThresholdCVar() noexcept {
  try {
    xello::hid::EnsureHidCVarsRegistered();
    if (const auto val =
            xello::base::CVarRegistry::Instance().Get<std::int64_t>("hid.trigger_threshold");
        val.has_value()) {
      return static_cast<std::uint32_t>(
          std::clamp<std::int64_t>(*val, 0, static_cast<std::int64_t>(k_max_trigger_threshold)));
    }
    return 0U;
  } catch (...) {
    return 0U;
  }
}

void ApplyDeadzonesToMacInput(xello::hid::MacInputSystem* mac_input) {
  if (mac_input == nullptr) {
    return;
  }
  xello::hid::EnsureHidCVarsRegistered();
  const xello::hid::GamepadMappingConfig cvar_cfg = xello::hid::GamepadMappingConfig::FromCVars();

  xello::hid::GamepadMappingConfig gc_cfg = mac_input->gc_driver().GetMappingConfig();
  gc_cfg.left_deadzone = cvar_cfg.left_deadzone;
  gc_cfg.right_deadzone = cvar_cfg.right_deadzone;
  gc_cfg.trigger_threshold = cvar_cfg.trigger_threshold;
  mac_input->gc_driver().SetMappingConfig(gc_cfg);

  xello::hid::GamepadMappingConfig kb_cfg = mac_input->keyboard_driver().GetMappingConfig();
  kb_cfg.left_deadzone = cvar_cfg.left_deadzone;
  kb_cfg.right_deadzone = cvar_cfg.right_deadzone;
  kb_cfg.trigger_threshold = cvar_cfg.trigger_threshold;
  mac_input->keyboard_driver().SetMappingConfig(kb_cfg);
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

void ClearAllRuntimeOverrides(XelloEngine* engine) {
  if (engine != nullptr) {
    std::scoped_lock lock(engine->meta_mutex);
    engine->audio_muted.ClearRuntimeOverride();
    engine->audio_force_stereo.ClearRuntimeOverride();
    engine->upscaler_mode.ClearRuntimeOverride();
    engine->edram_mode.ClearRuntimeOverride();
    engine->readback_mode.ClearRuntimeOverride();
    engine->license_mask.ClearRuntimeOverride();
    engine->frame_interpolation_enabled.ClearRuntimeOverride();
    engine->neural_optical_flow_enabled.ClearRuntimeOverride();
    engine->hdr_edr_enabled.ClearRuntimeOverride();
    engine->target_fps.ClearRuntimeOverride();
    engine->resolution_scale.ClearRuntimeOverride();
    engine->rumble_enabled.ClearRuntimeOverride();
    engine->left_deadzone.ClearRuntimeOverride();
    engine->right_deadzone.ClearRuntimeOverride();
    engine->trigger_threshold.ClearRuntimeOverride();
    engine->aot_cache_enabled.ClearRuntimeOverride();
    engine->shader_cache_enabled.ClearRuntimeOverride();
    engine->network_mode.ClearRuntimeOverride();
  }
  auto& reg = xello::base::CVarRegistry::Instance();
  (void)reg.ClearLayer(xello::base::CVarSource::kRuntimeOverride);
  (void)reg.ClearLayer(xello::base::CVarSource::kProfileToml);
}

// Re-syncs explicitly configured global preferences prior to launching a title so stale
// kProfileToml / kRuntimeOverride values from a previous session never bleed into Title B, while
// leaving untouched settings at kDefault so ApplyHostTierDefaults() takes effect cleanly.
void SyncGlobalCVarsBeforeTitleLaunch(const XelloEngine* engine) {
  std::optional<xello::gpu::metal4::EdramModeOverride> edram;
  std::optional<xello::gpu::metal4::ReadbackMode> readback;
  std::optional<std::uint32_t> license_mask;
  std::optional<xello::gpu::metal4::UpscalerMode> upscaler;
  std::optional<bool> frame_interp;
  std::optional<bool> neural_optflow;
  std::optional<bool> hdr_edr;
  std::optional<std::uint32_t> target_fps;
  std::optional<std::uint32_t> res_scale;
  std::optional<bool> audio_muted;
  std::optional<bool> audio_force_stereo;
  std::optional<bool> rumble;
  std::optional<std::uint32_t> left_deadzone;
  std::optional<std::uint32_t> right_deadzone;
  std::optional<std::uint32_t> trigger_threshold;
  std::optional<bool> aot_enabled;
  std::optional<bool> shader_cache;
  std::optional<XelloNetworkMode> net_mode;
  {
    std::scoped_lock lock(engine->meta_mutex);
    edram = engine->edram_mode.global_value;
    readback = engine->readback_mode.global_value;
    license_mask = engine->license_mask.global_value;
    upscaler = engine->upscaler_mode.global_value;
    frame_interp = engine->frame_interpolation_enabled.global_value;
    neural_optflow = engine->neural_optical_flow_enabled.global_value;
    hdr_edr = engine->hdr_edr_enabled.global_value;
    target_fps = engine->target_fps.global_value;
    res_scale = engine->resolution_scale.global_value;
    audio_muted = engine->audio_muted.global_value;
    audio_force_stereo = engine->audio_force_stereo.global_value;
    rumble = engine->rumble_enabled.global_value;
    left_deadzone = engine->left_deadzone.global_value;
    right_deadzone = engine->right_deadzone.global_value;
    trigger_threshold = engine->trigger_threshold.global_value;
    aot_enabled = engine->aot_cache_enabled.global_value;
    shader_cache = engine->shader_cache_enabled.global_value;
    net_mode = engine->network_mode.global_value;
  }

  EnsureBridgeAndCoreCVarsRegistered();
  (void)xello::base::CVarRegistry::Instance().ClearLayer(xello::base::CVarSource::kProfileToml);

  constexpr auto k_global = xello::base::CVarSource::kGlobalToml;
  if (edram.has_value()) {
    (void)SetBridgeCVar<std::string>("gpu", "edram_mode", "auto",
                                     std::string(xello::gpu::metal4::EdramModeOverrideName(*edram)),
                                     k_global);
  }
  if (readback.has_value()) {
    (void)SetBridgeCVar<std::string>("gpu", "readback_mode", "auto",
                                     std::string(xello::gpu::metal4::ReadbackModeName(*readback)),
                                     k_global);
  }
  if (license_mask.has_value()) {
    (void)SetBridgeCVar<std::int64_t>(
        "xam", "license_mask", -1,
        static_cast<std::int64_t>(static_cast<std::int32_t>(*license_mask)), k_global);
  }
  if (upscaler.has_value()) {
    (void)SetBridgeCVar<std::string>("gpu", "upscaler", "spatial",
                                     std::string(xello::gpu::metal4::UpscalerModeName(*upscaler)),
                                     k_global);
  }
  if (frame_interp.has_value()) {
    (void)SetBridgeCVar<bool>("gpu", "frame_interpolation", false, *frame_interp, k_global);
  }
  if (neural_optflow.has_value()) {
    (void)SetBridgeCVar<bool>("gpu", "neural_optical_flow", false, *neural_optflow, k_global);
  }
  if (hdr_edr.has_value()) {
    (void)SetBridgeCVar<bool>("gpu", "hdr_edr", true, *hdr_edr, k_global);
  }
  if (target_fps.has_value()) {
    (void)SetBridgeCVar<std::int64_t>("gpu", "target_fps", 120,
                                      static_cast<std::int64_t>(*target_fps), k_global);
  }
  if (res_scale.has_value()) {
    (void)SetBridgeCVar<std::int64_t>("gpu", "resolution_scale", 1,
                                      static_cast<std::int64_t>(*res_scale), k_global);
  }
  if (audio_muted.has_value()) {
    (void)SetBridgeCVar<bool>("apu", "mute", false, *audio_muted, k_global);
  }
  if (audio_force_stereo.has_value()) {
    (void)SetBridgeCVar<bool>("apu", "force_stereo", false, *audio_force_stereo, k_global);
  }
  if (rumble.has_value()) {
    (void)SetBridgeCVar<bool>("hid", "rumble", true, *rumble, k_global);
  }
  if (left_deadzone.has_value()) {
    (void)SetBridgeCVar<std::int64_t>("hid", "left_deadzone", 0,
                                      static_cast<std::int64_t>(*left_deadzone), k_global);
  }
  if (right_deadzone.has_value()) {
    (void)SetBridgeCVar<std::int64_t>("hid", "right_deadzone", 0,
                                      static_cast<std::int64_t>(*right_deadzone), k_global);
  }
  if (trigger_threshold.has_value()) {
    (void)SetBridgeCVar<std::int64_t>("hid", "trigger_threshold", 0,
                                      static_cast<std::int64_t>(*trigger_threshold), k_global);
  }
  if (aot_enabled.has_value()) {
    (void)SetBridgeCVar<bool>("cpu", "aot_enabled", true, *aot_enabled, k_global);
  }
  if (shader_cache.has_value()) {
    (void)SetBridgeCVar<bool>("gpu", "shader_cache_enabled", true, *shader_cache, k_global);
  }
  if (net_mode.has_value()) {
    const std::string mode_str =
        (*net_mode == XELLO_NETWORK_MODE_SYSTEM_LINK) ? "system_link" : "offline";
    (void)SetBridgeCVar<std::string>("net", "mode", std::string("offline"), mode_str, k_global);
  }
}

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

void ApplyNonLayerPreferencesToEmulator(const XelloEngine* engine, xello::runtime::Emulator* emu) {
  if (engine == nullptr || emu == nullptr || !emu->IsInitialized()) {
    return;
  }
  LayeredSetting<xello::gpu::metal4::UpscalerMode> upscaler{};
  LayeredSetting<xello::gpu::metal4::ReadbackMode> readback{};
  LayeredSetting<std::uint32_t> license_mask{};
  LayeredSetting<bool> frame_interp{};
  LayeredSetting<bool> neural_optflow{};
  LayeredSetting<std::uint32_t> target_fps{};
  LayeredSetting<std::uint32_t> res_scale{};
  LayeredSetting<bool> muted{};
  LayeredSetting<bool> force_stereo{};
  LayeredSetting<bool> rumble{};
  std::filesystem::path trace_path;
  {
    std::scoped_lock lock(engine->meta_mutex);
    upscaler = engine->upscaler_mode;
    readback = engine->readback_mode;
    license_mask = engine->license_mask;
    frame_interp = engine->frame_interpolation_enabled;
    neural_optflow = engine->neural_optical_flow_enabled;
    target_fps = engine->target_fps;
    res_scale = engine->resolution_scale;
    muted = engine->audio_muted;
    force_stereo = engine->audio_force_stereo;
    rumble = engine->rumble_enabled;
    trace_path = engine->pending_gpu_trace_path;
  }

  const auto& cvars = xello::base::CVarRegistry::Instance();
  const xello::gpu::metal4::MetalFxCVarSettings fx_cvars =
      xello::gpu::metal4::GetMetalFxCVarSettings();
  const xello::gpu::metal4::UpscalerMode eff_upscaler =
      upscaler.runtime_override.has_value()
          ? *upscaler.runtime_override
          : xello::gpu::metal4::ParseUpscalerMode(fx_cvars.upscaler);
  const bool eff_frame_interp = frame_interp.runtime_override.has_value()
                                    ? *frame_interp.runtime_override
                                    : fx_cvars.frame_interpolation;
  const bool eff_neural_optflow = neural_optflow.runtime_override.has_value()
                                      ? *neural_optflow.runtime_override
                                      : QueryNeuralOpticalFlowCVar();
  const std::uint32_t eff_target_fps =
      target_fps.runtime_override.has_value()
          ? *target_fps.runtime_override
          : ((fx_cvars.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(fx_cvars.target_fps));
  const std::uint32_t eff_res_scale = res_scale.runtime_override.has_value()
                                          ? *res_scale.runtime_override
                                          : QueryResolutionScaleCVar();
  const bool eff_muted = muted.runtime_override.has_value()
                             ? *muted.runtime_override
                             : cvars.Get<bool>("apu.mute").value_or(muted.EffectiveOr(false));
  const bool eff_stereo =
      force_stereo.runtime_override.has_value()
          ? *force_stereo.runtime_override
          : cvars.Get<bool>("apu.force_stereo").value_or(force_stereo.EffectiveOr(false));
  const bool eff_rumble = rumble.runtime_override.has_value()
                              ? *rumble.runtime_override
                              : cvars.Get<bool>("hid.rumble").value_or(rumble.EffectiveOr(true));

  emu->SetUpscalerMode(eff_upscaler);
  emu->SetFrameInterpolationEnabled(eff_frame_interp);
  ForwardNeuralOpticalFlow(emu, eff_neural_optflow);
  // Safe off-main because emu has no CAMetalLayer attached yet.
  emu->SetTargetFps(eff_target_fps);
  ForwardResolutionScale(emu, eff_res_scale);

  if (auto* m4 = dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emu->graphics_system());
      m4 != nullptr) {
    if (readback.runtime_override.has_value()) {
      m4->SetReadbackMode(*readback.runtime_override);
    }
    if (!trace_path.empty()) {
      m4->ConfigureFrameCapture(1U, trace_path);
    }
  }

  if (license_mask.runtime_override.has_value()) {
    if (xello::kernel::KernelState* ks = emu->kernel_state(); ks != nullptr) {
      if (xello::kernel::xam::XamState* xam = xello::kernel::xam::FindXamState(*ks);
          xam != nullptr) {
        xam->content_manager().SetLicenseMask(*license_mask.runtime_override);
      }
    }
  }

  if (xello::apu::IAudioSystem* apu = emu->audio_system(); apu != nullptr) {
    apu->SetMuted(eff_muted);
    apu->SetForceStereo(eff_stereo);
  }
  if (auto* mac_input = GetMacInputSystem(emu); mac_input != nullptr) {
    mac_input->SetRumbleEnabled(eff_rumble);
    ApplyDeadzonesToMacInput(mac_input);
  }
  InstallGuideCallbackOnEmulator(emu, engine->callbacks);
  InstallFramePresentCallbackOnEmulator(emu, engine->frame_timing);
}

}  // namespace xello::bridge::detail

using namespace xello::bridge::detail;

extern "C" {

int32_t xello_engine_set_audio_muted_with_source(XelloEngine* engine, uint8_t muted,
                                                 XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool want_muted = (muted != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  const bool session_active = IsEngineSessionActive(engine);
  (void)xello::apu::RegisterApuCVars();
  if (!SetBridgeCVar<bool>("apu", "mute", false, want_muted, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->audio_muted.Set(want_muted, cpp_src);
    if (!session_active && !is_rt) {
      engine->audio_muted.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  (void)xello::apu::RegisterApuCVars();
  if (!SetBridgeCVar<bool>("apu", "force_stereo", false, want_stereo, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->audio_force_stereo.Set(want_stereo, cpp_src);
    if (!session_active && !is_rt) {
      engine->audio_force_stereo.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<std::string>("gpu", "upscaler", "spatial",
                                  std::string(xello::gpu::metal4::UpscalerModeName(cpp_mode)),
                                  cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->upscaler_mode.Set(cpp_mode, cpp_src);
    if (!session_active && !is_rt) {
      engine->upscaler_mode.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<bool>("gpu", "frame_interpolation", false, flag, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->frame_interpolation_enabled.Set(flag, cpp_src);
    if (!session_active && !is_rt) {
      engine->frame_interpolation_enabled.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  RegisterNeuralOpticalFlowCVar();
  if (!SetBridgeCVar<bool>("gpu", "neural_optical_flow", false, flag, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->neural_optical_flow_enabled.Set(flag, cpp_src);
    if (!session_active && !is_rt) {
      engine->neural_optical_flow_enabled.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<bool>("gpu", "hdr_edr", true, flag, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->hdr_edr_enabled.Set(flag, cpp_src);
    if (!session_active && !is_rt) {
      engine->hdr_edr_enabled.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterMetalFxCVars();
  if (!SetBridgeCVar<std::int64_t>("gpu", "target_fps", 120, static_cast<std::int64_t>(target_fps),
                                   cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->target_fps.Set(target_fps, cpp_src);
    if (!session_active && !is_rt) {
      engine->target_fps.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  RegisterResolutionScaleCVar();
  if (!SetBridgeCVar<std::int64_t>("gpu", "resolution_scale", 1, static_cast<std::int64_t>(scale),
                                   cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->resolution_scale.Set(scale, cpp_src);
    if (!session_active && !is_rt) {
      engine->resolution_scale.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::hid::EnsureHidCVarsRegistered();
  if (!SetBridgeCVar<bool>("hid", "rumble", true, flag, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->rumble_enabled.Set(flag, cpp_src);
    if (!session_active && !is_rt) {
      engine->rumble_enabled.ClearRuntimeOverride();
    }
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

int32_t xello_engine_set_left_deadzone_with_source(XelloEngine* engine, uint32_t deadzone,
                                                   XelloCVarSource source) {
  if (engine == nullptr || deadzone > k_max_stick_deadzone) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  const bool session_active = IsEngineSessionActive(engine);
  xello::hid::EnsureHidCVarsRegistered();
  if (!SetBridgeCVar<std::int64_t>("hid", "left_deadzone", 0, static_cast<std::int64_t>(deadzone),
                                   cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->left_deadzone.Set(deadzone, cpp_src);
    if (!session_active && !is_rt) {
      engine->left_deadzone.ClearRuntimeOverride();
    }
  }
  SyncHidDeadzonesToLiveOrIdle(engine);
  return 0;
}

int32_t xello_engine_set_left_deadzone_ex(XelloEngine* engine, uint32_t deadzone,
                                          uint8_t is_runtime_override) {
  return xello_engine_set_left_deadzone_with_source(engine, deadzone,
                                                    ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_left_deadzone(XelloEngine* engine, uint32_t deadzone) {
  return xello_engine_set_left_deadzone_with_source(engine, deadzone,
                                                    XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint32_t xello_engine_get_left_deadzone(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 0U;
  }
  return QueryLeftDeadzoneCVar();
}

int32_t xello_engine_set_right_deadzone_with_source(XelloEngine* engine, uint32_t deadzone,
                                                    XelloCVarSource source) {
  if (engine == nullptr || deadzone > k_max_stick_deadzone) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  const bool session_active = IsEngineSessionActive(engine);
  xello::hid::EnsureHidCVarsRegistered();
  if (!SetBridgeCVar<std::int64_t>("hid", "right_deadzone", 0, static_cast<std::int64_t>(deadzone),
                                   cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->right_deadzone.Set(deadzone, cpp_src);
    if (!session_active && !is_rt) {
      engine->right_deadzone.ClearRuntimeOverride();
    }
  }
  SyncHidDeadzonesToLiveOrIdle(engine);
  return 0;
}

int32_t xello_engine_set_right_deadzone_ex(XelloEngine* engine, uint32_t deadzone,
                                           uint8_t is_runtime_override) {
  return xello_engine_set_right_deadzone_with_source(engine, deadzone,
                                                     ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_right_deadzone(XelloEngine* engine, uint32_t deadzone) {
  return xello_engine_set_right_deadzone_with_source(engine, deadzone,
                                                     XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint32_t xello_engine_get_right_deadzone(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 0U;
  }
  return QueryRightDeadzoneCVar();
}

int32_t xello_engine_set_trigger_threshold_with_source(XelloEngine* engine, uint32_t threshold,
                                                       XelloCVarSource source) {
  if (engine == nullptr || threshold > k_max_trigger_threshold) {
    return -1;
  }
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  const bool session_active = IsEngineSessionActive(engine);
  xello::hid::EnsureHidCVarsRegistered();
  if (!SetBridgeCVar<std::int64_t>("hid", "trigger_threshold", 0,
                                   static_cast<std::int64_t>(threshold), cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->trigger_threshold.Set(threshold, cpp_src);
    if (!session_active && !is_rt) {
      engine->trigger_threshold.ClearRuntimeOverride();
    }
  }
  SyncHidDeadzonesToLiveOrIdle(engine);
  return 0;
}

int32_t xello_engine_set_trigger_threshold_ex(XelloEngine* engine, uint32_t threshold,
                                              uint8_t is_runtime_override) {
  return xello_engine_set_trigger_threshold_with_source(engine, threshold,
                                                        ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_trigger_threshold(XelloEngine* engine, uint32_t threshold) {
  return xello_engine_set_trigger_threshold_with_source(engine, threshold,
                                                        XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint32_t xello_engine_get_trigger_threshold(const XelloEngine* engine) {
  if (engine == nullptr) {
    return 0U;
  }
  return QueryTriggerThresholdCVar();
}

int32_t xello_engine_set_aot_cache_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                       XelloCVarSource source) {
  if (engine == nullptr) {
    return -1;
  }
  const bool flag = (enabled != 0U);
  const xello::base::CVarSource cpp_src = ToCppCVarSource(source);
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  const bool session_active = IsEngineSessionActive(engine);
  xello::cpu::aot::RegisterAotCVars();
  if (!SetBridgeCVar<bool>("cpu", "aot_enabled", true, flag, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->aot_cache_enabled.Set(flag, cpp_src);
    if (!session_active && !is_rt) {
      engine->aot_cache_enabled.ClearRuntimeOverride();
    }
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterShaderCacheCVars();
  if (!SetBridgeCVar<bool>("gpu", "shader_cache_enabled", true, flag, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->shader_cache_enabled.Set(flag, cpp_src);
    if (!session_active && !is_rt) {
      engine->shader_cache_enabled.ClearRuntimeOverride();
    }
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
          hdr_edr = engine->hdr_edr_enabled.EffectiveOr(true);
          hdr_edr_rt = engine->hdr_edr_enabled.HasRuntimeOverride();
          target_fps = engine->target_fps.EffectiveOr(120U);
          target_fps_rt = engine->target_fps.HasRuntimeOverride();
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
      DispatchMainQueueDetachThenOffload(emu);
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
    hdr_enabled = engine->hdr_edr_enabled.EffectiveOr(true);
    hdr_edr_rt = engine->hdr_edr_enabled.HasRuntimeOverride();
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
  const bool is_rt = (cpp_src == xello::base::CVarSource::kRuntimeOverride);
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterEdramModeCVar();
  const std::string mode_str(xello::gpu::metal4::EdramModeOverrideName(cpp_mode));
  if (!SetBridgeCVar<std::string>("gpu", "edram_mode", "auto", mode_str, cpp_src, session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->edram_mode.Set(cpp_mode, cpp_src);
    if (!session_active && !is_rt) {
      engine->edram_mode.ClearRuntimeOverride();
    }
  }
  return 0;
}

int32_t xello_engine_set_edram_mode_ex(XelloEngine* engine, XelloEdramMode mode,
                                       uint8_t is_runtime_override) {
  return xello_engine_set_edram_mode_with_source(engine, mode,
                                                 ToBridgeCVarSource(is_runtime_override));
}

int32_t xello_engine_set_edram_mode(XelloEngine* engine, XelloEdramMode mode) {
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::gpu::metal4::RegisterReadbackModeCVar();
  const std::string mode_str(xello::gpu::metal4::ReadbackModeName(cpp_mode));
  if (!SetBridgeCVar<std::string>("gpu", "readback_mode", "auto", mode_str, cpp_src,
                                  session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->readback_mode.Set(cpp_mode, cpp_src);
    if (!session_active && !is_rt_override) {
      engine->readback_mode.ClearRuntimeOverride();
    }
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
  return xello_engine_set_readback_mode_with_source(engine, mode, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

XelloReadbackMode xello_engine_get_readback_mode(const XelloEngine* engine) {
  if (engine == nullptr) {
    return XELLO_READBACK_MODE_AUTO;
  }
  bool use_runtime_override = false;
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    use_runtime_override = engine->readback_mode.HasRuntimeOverride();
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
  const bool session_active = IsEngineSessionActive(engine);
  (void)xello::kernel::xam::QueryLicenseMaskCVar();
  const auto signed_mask = static_cast<std::int64_t>(static_cast<std::int32_t>(mask));
  if (!SetBridgeCVar<std::int64_t>("xam", "license_mask", -1, signed_mask, cpp_src,
                                   session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->license_mask.Set(mask, cpp_src);
    if (!session_active && !is_rt_override) {
      engine->license_mask.ClearRuntimeOverride();
    }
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
  return xello_engine_set_license_mask_with_source(engine, mask, XELLO_CVAR_SOURCE_GLOBAL_CONFIG);
}

uint32_t xello_engine_get_license_mask(const XelloEngine* engine) {
  if (engine == nullptr) {
    return xello::kernel::xam::default_offline_license_mask;
  }
  return xello::kernel::xam::QueryLicenseMaskCVar();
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
  const bool session_active = IsEngineSessionActive(engine);
  xello::net::RegisterNetworkCVars();
  const std::string mode_str = (mode == XELLO_NETWORK_MODE_SYSTEM_LINK) ? "system_link" : "offline";
  if (!SetBridgeCVar<std::string>("net", "mode", std::string("offline"), mode_str, cpp_src,
                                  session_active)) {
    return -1;
  }
  {
    std::scoped_lock meta_lock(engine->meta_mutex);
    engine->network_mode.Set(mode, cpp_src);
    if (!session_active && !is_rt) {
      engine->network_mode.ClearRuntimeOverride();
    }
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

int32_t xello_engine_set_user_profiles_dir(XelloEngine* engine, const char* path_utf8) {
  if (engine == nullptr) {
    return -1;
  }
  std::scoped_lock meta_lock(engine->meta_mutex);
  engine->user_profiles_dir = (path_utf8 != nullptr) ? std::string(path_utf8) : "";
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

}  // extern "C"
