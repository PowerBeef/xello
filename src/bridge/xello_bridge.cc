// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/host_telemetry.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/kernel_state.h"
#include "xello/memory/memory.h"
#include "xello/net/mac_network_system.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/playtest_harness.h"
#include "xello/runtime/telemetry.h"
#include "xello/runtime/title_profile.h"

#include "bridge_internal.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <memory>
#include <pthread.h>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace xello::bridge::detail {

namespace {

namespace fs = std::filesystem;

[[nodiscard]] std::uint64_t QueryResidentMemoryBytes() noexcept {
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                  &count) == KERN_SUCCESS) {
    return static_cast<std::uint64_t>(vm_info.phys_footprint);
  }
  return 0ULL;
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

bool IsOnMainThread() noexcept {
  return ::pthread_main_np() != 0;
}

std::string ToLowerAscii(std::string_view input) {
  std::string out;
  out.reserve(input.size());
  for (const unsigned char ch : input) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

xello::base::CVarSource ToCppCVarSource(XelloCVarSource source) noexcept {
  return (source == XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE) ? xello::base::CVarSource::kRuntimeOverride
                                                        : xello::base::CVarSource::kGlobalToml;
}

XelloCVarSource ToBridgeCVarSource(uint8_t is_runtime_override) noexcept {
  return (is_runtime_override != 0U) ? XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE
                                     : XELLO_CVAR_SOURCE_GLOBAL_CONFIG;
}

bool IsEngineSessionActive(const XelloEngine* engine) noexcept {
  if (engine == nullptr) {
    return false;
  }
  const XelloSessionState st = engine->session_state.load(std::memory_order_acquire);
  return st == XELLO_SESSION_LOADING || st == XELLO_SESSION_RUNNING || st == XELLO_SESSION_PAUSED;
}

XelloGuideButtonAction ToBridgeGuideAction(xello::hid::GuideButtonAction action) noexcept {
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

XelloEdramMode ToBridgeEdramMode(xello::gpu::metal4::EdramModeOverride mode) noexcept {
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

XelloReadbackMode ToBridgeReadbackMode(xello::gpu::metal4::ReadbackMode mode) noexcept {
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

std::string NormalizeRelativeXexPath(std::string_view raw) {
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

std::string BuildGameVfsPath(std::string_view normalized_rel_path) {
  std::string vfs_path = "game:\\";
  vfs_path.reserve(vfs_path.size() + normalized_rel_path.size());
  for (const char ch : normalized_rel_path) {
    vfs_path.push_back((ch == '/') ? '\\' : ch);
  }
  return vfs_path;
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

std::shared_ptr<xello::runtime::Emulator> AcquireEmulator(const XelloEngine* engine) noexcept {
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

xello::hid::MacInputSystem* GetMacInputSystem(const xello::runtime::Emulator* emu) noexcept {
  return (emu != nullptr) ? dynamic_cast<xello::hid::MacInputSystem*>(emu->input_system())
                          : nullptr;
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

ActiveMacInputRef AcquireActiveMacInput(const XelloEngine* engine) {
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
          rumble = engine->rumble_enabled.EffectiveOr(true);
        }
        created->SetRumbleEnabled(rumble);
        ApplyDeadzonesToMacInput(created.get());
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

}  // namespace xello::bridge::detail

using namespace xello::bridge::detail;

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
  const xello::cpu::a64::A64CpuFeatures& cpu_feat = xello::cpu::a64::A64CpuFeatures::DetectHost();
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
  out_telemetry->has_feat_rpres = cpu_feat.feat_rpres ? 1U : 0U;

  return 0;
}

uint64_t xello_recommend_texture_cache_budget_mib(uint64_t unified_memory_bytes) {
  xello::runtime::HostCapabilityProbe probe = xello::runtime::HostCapabilityProbe::DetectLiveHost();
  probe.unified_memory_bytes = unified_memory_bytes;
  return xello::runtime::RecommendHostTierDefaults(probe).texture_cache_budget_mib;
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
      muted = engine->audio_muted.EffectiveOr(false);
      force_stereo = engine->audio_force_stereo.EffectiveOr(false);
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
      aot_enabled = engine->aot_cache_enabled.EffectiveOr(true);
      shader_enabled = engine->shader_cache_enabled.EffectiveOr(true);
      upscaler = engine->upscaler_mode.EffectiveOr(xello::gpu::metal4::UpscalerMode::kSpatial);
      frame_interp = engine->frame_interpolation_enabled.EffectiveOr(false);
      neural_optflow = engine->neural_optical_flow_enabled.EffectiveOr(false);
      hdr_edr = engine->hdr_edr_enabled.EffectiveOr(true);
      target_fps = engine->target_fps.EffectiveOr(120U);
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
    fallback_neural_optflow = engine->neural_optical_flow_enabled.EffectiveOr(false);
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

  const std::filesystem::path dst_path(out_png_path);
  std::error_code ec;
  if (dst_path.has_parent_path()) {
    (void)std::filesystem::create_directories(dst_path.parent_path(), ec);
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
  const std::filesystem::path trace_path(out_gputrace_path);
  std::error_code ec;
  if (trace_path.has_parent_path()) {
    (void)std::filesystem::create_directories(trace_path.parent_path(), ec);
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

}  // extern "C"
