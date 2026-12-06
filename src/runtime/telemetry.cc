// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/telemetry.h"

#include "xello/apu/audio_system.h"
#include "xello/base/clock.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/runtime/title_profile.h"

#include <iomanip>
#include <sstream>

namespace xello::runtime {

namespace {

constexpr std::uint64_t ns_per_ms = 1'000'000ULL;

}  // namespace

TelemetryCollector::TelemetryCollector() noexcept
    : start_uptime_ns_(xello::base::QueryHostUptimeNs()) {}

void TelemetryCollector::Reset(std::uint32_t title_id, std::uint32_t media_id) noexcept {
  title_id_.store(title_id, std::memory_order_relaxed);
  media_id_.store(media_id, std::memory_order_relaxed);
  guest_threads_active_.store(0U, std::memory_order_relaxed);
  compiled_functions_.store(0U, std::memory_order_relaxed);
  swap_count_.store(0U, std::memory_order_relaxed);
  vblank_count_.store(0U, std::memory_order_relaxed);
  audio_frames_.store(0U, std::memory_order_relaxed);
  applied_patches_.store(0U, std::memory_order_relaxed);
  applied_patch_bytes_.store(0U, std::memory_order_relaxed);
  unimplemented_ordinals_.store(0U, std::memory_order_relaxed);
  start_uptime_ns_.store(xello::base::QueryHostUptimeNs(), std::memory_order_release);
}

void TelemetryCollector::SetTitleInfo(std::uint32_t title_id, std::uint32_t media_id) noexcept {
  title_id_.store(title_id, std::memory_order_relaxed);
  media_id_.store(media_id, std::memory_order_relaxed);
}

void TelemetryCollector::SetGuestThreadsActive(std::uint32_t count) noexcept {
  guest_threads_active_.store(count, std::memory_order_relaxed);
}

void TelemetryCollector::IncrementGuestThreadsActive() noexcept {
  guest_threads_active_.fetch_add(1U, std::memory_order_relaxed);
}

void TelemetryCollector::DecrementGuestThreadsActive() noexcept {
  std::uint32_t current = guest_threads_active_.load(std::memory_order_relaxed);
  while (current > 0U && !guest_threads_active_.compare_exchange_weak(current, current - 1U,
                                                                      std::memory_order_relaxed)) {
  }
}

void TelemetryCollector::SetCompiledFunctions(std::uint64_t count) noexcept {
  compiled_functions_.store(count, std::memory_order_relaxed);
}

void TelemetryCollector::IncrementCompiledFunctions(std::uint64_t delta) noexcept {
  compiled_functions_.fetch_add(delta, std::memory_order_relaxed);
}

void TelemetryCollector::SetSwapCount(std::uint64_t count) noexcept {
  swap_count_.store(count, std::memory_order_relaxed);
}

void TelemetryCollector::IncrementSwapCount(std::uint64_t delta) noexcept {
  swap_count_.fetch_add(delta, std::memory_order_relaxed);
}

void TelemetryCollector::SetVBlankCount(std::uint64_t count) noexcept {
  vblank_count_.store(count, std::memory_order_relaxed);
}

void TelemetryCollector::IncrementVBlankCount(std::uint64_t delta) noexcept {
  vblank_count_.fetch_add(delta, std::memory_order_relaxed);
}

void TelemetryCollector::SetAudioFrames(std::uint64_t count) noexcept {
  audio_frames_.store(count, std::memory_order_relaxed);
}

void TelemetryCollector::IncrementAudioFrames(std::uint64_t delta) noexcept {
  audio_frames_.fetch_add(delta, std::memory_order_relaxed);
}

void TelemetryCollector::SetAppliedPatches(std::uint64_t count, std::uint64_t bytes) noexcept {
  applied_patches_.store(count, std::memory_order_relaxed);
  applied_patch_bytes_.store(bytes, std::memory_order_relaxed);
}

void TelemetryCollector::AddAppliedPatches(std::uint64_t count, std::uint64_t bytes) noexcept {
  applied_patches_.fetch_add(count, std::memory_order_relaxed);
  applied_patch_bytes_.fetch_add(bytes, std::memory_order_relaxed);
}

void TelemetryCollector::SetUnimplementedOrdinals(std::uint64_t count) noexcept {
  unimplemented_ordinals_.store(count, std::memory_order_relaxed);
}

void TelemetryCollector::IncrementUnimplementedOrdinals(std::uint64_t delta) noexcept {
  unimplemented_ordinals_.fetch_add(delta, std::memory_order_relaxed);
}

TelemetrySnapshot TelemetryCollector::Capture(
    const xello::gpu::IGraphicsSystem* graphics, const xello::apu::IAudioSystem* audio,
    const xello::hid::IInputSystem* input,
    const xello::cpu::aot::AotCacheManager* aot_cache) const noexcept {
  const std::uint64_t now_ns = xello::base::QueryHostUptimeNs();
  const std::uint64_t start_ns = start_uptime_ns_.load(std::memory_order_acquire);
  const std::uint64_t elapsed_ns = (now_ns >= start_ns) ? (now_ns - start_ns) : 0ULL;

  TelemetrySnapshot snap{};
  snap.title_id = title_id_.load(std::memory_order_relaxed);
  snap.media_id = media_id_.load(std::memory_order_relaxed);
  snap.guest_threads_active = guest_threads_active_.load(std::memory_order_relaxed);
  snap.compiled_functions = compiled_functions_.load(std::memory_order_relaxed);
  snap.swap_count =
      (graphics != nullptr) ? graphics->swap_count() : swap_count_.load(std::memory_order_relaxed);
  snap.vblank_count = (graphics != nullptr) ? graphics->vblank_count()
                                            : vblank_count_.load(std::memory_order_relaxed);
  if (graphics != nullptr) {
    if (const auto* metal4 =
            dynamic_cast<const xello::gpu::metal4::Metal4GraphicsSystem*>(graphics);
        metal4 != nullptr) {
      const xello::gpu::metal4::Metal4GraphicsStats gs = metal4->Stats();
      snap.shader_archive_enabled = gs.pipelines.archive_enabled;
      snap.shader_archive_loaded = gs.pipelines.archive_loaded;
      snap.shader_archive_load_ms = gs.pipelines.archive_load_ms;
      snap.shader_archive_lookup_compiles = gs.pipelines.archive_lookup_enabled_compiles;
      snap.shader_archive_flush_count = gs.pipelines.archive_flush_count;
      snap.shader_archive_bytes_on_disk = gs.pipelines.archive_bytes_on_disk;
      snap.shader_archive_corrupt_recoveries = gs.pipelines.archive_corrupt_recoveries;

      snap.upscaler_mode = static_cast<std::uint8_t>(gs.upscaler_mode);
      snap.frame_interpolation_enabled = gs.frame_interpolation_enabled;
      snap.neural_optical_flow_enabled = gs.neural_optical_flow_enabled;
      snap.neural_optical_flow_active = gs.neural_optical_flow_active;
      snap.hdr_edr_enabled = gs.hdr_edr_enabled;
      snap.hdr_edr_active = gs.hdr_edr_active;
      snap.supports_neural_accelerators = gs.supports_neural_accelerators;
      snap.layer_attached = gs.layer_attached;
      snap.target_fps = gs.target_fps;
      snap.max_edr_headroom = gs.max_edr_headroom;
      snap.metalfx_spatial_passes = gs.metalfx.spatial_passes_encoded;
      snap.metalfx_temporal_passes = gs.metalfx.temporal_passes_encoded;
      snap.metalfx_interpolation_passes = gs.metalfx.interpolation_passes_encoded;
      snap.metalfx_optical_flow_passes = gs.metalfx_optical_flow_passes;
      snap.metalfx_last_spatial_gpu_ms = gs.metalfx.last_spatial_gpu_ms;
      snap.metalfx_last_temporal_gpu_ms = gs.metalfx.last_temporal_gpu_ms;
      snap.metalfx_last_interpolation_gpu_ms = gs.metalfx.last_interpolation_gpu_ms;
      snap.metalfx_last_optical_flow_gpu_ms = gs.metalfx_last_optical_flow_gpu_ms;
      snap.display_link_callbacks = gs.display_link.callbacks_delivered;
      snap.display_link_frames_presented = gs.display_link.frames_presented;
      snap.display_link_frame_interval_ms = gs.display_link.last_frame_interval_ms;
    }
  }
  if (aot_cache != nullptr) {
    try {
      const xello::cpu::aot::AotCacheStats as = aot_cache->Stats();
      snap.aot_enabled = as.enabled;
      snap.aot_warm_cache_loaded = as.warm_cache_loaded;
      snap.aot_warm_loaded_functions = as.warm_loaded_functions;
      snap.aot_active_functions = as.active_aot_functions;
      snap.aot_background_compiled_functions = as.background_compiled_functions;
      snap.aot_warm_boot_wx_toggles = as.warm_boot_wx_toggles;
      snap.aot_gameplay_wx_toggles = as.gameplay_wx_toggles;
      snap.aot_smc_invalidations = as.smc_invalidations;
      snap.aot_warm_load_ms = as.warm_load_ms;
    } catch (...) {
      snap.aot_enabled = false;
    }
  }
  if (audio != nullptr) {
    const xello::apu::AudioTelemetry apu_telem = audio->CaptureTelemetry();
    snap.audio_frames = apu_telem.frames_submitted;
    snap.audio_latency_ms = apu_telem.latency_ms;
    snap.audio_underruns = apu_telem.underruns;
    snap.audio_overruns = apu_telem.overruns;
    snap.audio_frames_rendered = apu_telem.frames_rendered;
    snap.xma_contexts_active = apu_telem.xma_contexts_active;
    snap.xma_packets_decoded = apu_telem.xma_packets_decoded;
    snap.xma_frames_decoded = apu_telem.xma_frames_decoded;
    snap.xma_muted_contexts = apu_telem.xma_muted_contexts;
    snap.audio_workgroup_joined = apu_telem.workgroup_joined;
    snap.audio_work_interval_active = apu_telem.work_interval_active;
  } else {
    snap.audio_frames = audio_frames_.load(std::memory_order_relaxed);
  }

  if (input != nullptr) {
    if (const auto* mac_input = dynamic_cast<const xello::hid::MacInputSystem*>(input);
        mac_input != nullptr) {
      snap.connected_controllers = mac_input->ConnectedUserCount();
      const xello::hid::InputLatencyStats lat = mac_input->GetLatencyStats();
      snap.input_poll_avg_us = lat.avg_poll_duration_us();
      snap.input_poll_max_us = lat.max_poll_duration_us();
      try {
        snap.guide_button_action = mac_input->QueryGuideButtonSetting();
      } catch (...) {
        snap.guide_button_action = xello::hid::GuideButtonAction::kUnknown;
      }
    } else if (const auto* null_input = dynamic_cast<const xello::hid::NullInputSystem*>(input);
               null_input != nullptr) {
      std::uint32_t connected = 0U;
      for (std::uint32_t i = 0U; i < xello::hid::max_input_users; ++i) {
        if (null_input->IsUserConnected(i)) {
          ++connected;
        }
      }
      snap.connected_controllers = connected;
    }
  }

  snap.applied_patches = applied_patches_.load(std::memory_order_relaxed);
  snap.applied_patch_bytes = applied_patch_bytes_.load(std::memory_order_relaxed);
  snap.unimplemented_ordinals = unimplemented_ordinals_.load(std::memory_order_relaxed);
  snap.uptime_ms = elapsed_ns / ns_per_ms;
  return snap;
}

std::string FormatTelemetryJson(const TelemetrySnapshot& snapshot) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3);
  out << '{' << R"("title_id":")" << TitleProfile::FormatTitleId(snapshot.title_id) << "\","
      << R"("media_id":")" << TitleProfile::FormatTitleId(snapshot.media_id) << "\","
      << "\"guest_threads_active\":" << snapshot.guest_threads_active << ','
      << "\"compiled_functions\":" << snapshot.compiled_functions << ','
      << "\"swap_count\":" << snapshot.swap_count << ','
      << "\"vblank_count\":" << snapshot.vblank_count << ','
      << "\"audio_frames\":" << snapshot.audio_frames << ','
      << "\"audio_latency_ms\":" << snapshot.audio_latency_ms << ','
      << "\"audio_underruns\":" << snapshot.audio_underruns << ','
      << "\"audio_overruns\":" << snapshot.audio_overruns << ','
      << "\"audio_frames_rendered\":" << snapshot.audio_frames_rendered << ','
      << "\"xma_contexts_active\":" << snapshot.xma_contexts_active << ','
      << "\"xma_packets_decoded\":" << snapshot.xma_packets_decoded << ','
      << "\"xma_frames_decoded\":" << snapshot.xma_frames_decoded << ','
      << "\"xma_muted_contexts\":" << snapshot.xma_muted_contexts << ','
      << "\"audio_workgroup_joined\":" << (snapshot.audio_workgroup_joined ? "true" : "false")
      << ',' << "\"audio_work_interval_active\":"
      << (snapshot.audio_work_interval_active ? "true" : "false") << ','
      << "\"connected_controllers\":" << snapshot.connected_controllers << ','
      << "\"input_poll_avg_us\":" << snapshot.input_poll_avg_us << ','
      << "\"input_poll_max_us\":" << snapshot.input_poll_max_us << ','
      << R"("guide_button_action":")"
      << xello::hid::GuideButtonActionName(snapshot.guide_button_action) << "\","
      << "\"aot_enabled\":" << (snapshot.aot_enabled ? "true" : "false") << ','
      << "\"aot_warm_cache_loaded\":" << (snapshot.aot_warm_cache_loaded ? "true" : "false") << ','
      << "\"aot_warm_loaded_functions\":" << snapshot.aot_warm_loaded_functions << ','
      << "\"aot_active_functions\":" << snapshot.aot_active_functions << ','
      << "\"aot_background_compiled_functions\":" << snapshot.aot_background_compiled_functions
      << ',' << "\"aot_warm_boot_wx_toggles\":" << snapshot.aot_warm_boot_wx_toggles << ','
      << "\"aot_gameplay_wx_toggles\":" << snapshot.aot_gameplay_wx_toggles << ','
      << "\"aot_smc_invalidations\":" << snapshot.aot_smc_invalidations << ','
      << "\"aot_warm_load_ms\":" << snapshot.aot_warm_load_ms << ','
      << "\"shader_archive_enabled\":" << (snapshot.shader_archive_enabled ? "true" : "false")
      << ',' << "\"shader_archive_loaded\":" << (snapshot.shader_archive_loaded ? "true" : "false")
      << ',' << "\"shader_archive_load_ms\":" << snapshot.shader_archive_load_ms << ','
      << "\"shader_archive_lookup_compiles\":" << snapshot.shader_archive_lookup_compiles << ','
      << "\"shader_archive_flush_count\":" << snapshot.shader_archive_flush_count << ','
      << "\"shader_archive_bytes_on_disk\":" << snapshot.shader_archive_bytes_on_disk << ','
      << "\"shader_archive_corrupt_recoveries\":" << snapshot.shader_archive_corrupt_recoveries
      << ',' << R"("upscaler_mode":")"
      << xello::gpu::metal4::UpscalerModeName(
             static_cast<xello::gpu::metal4::UpscalerMode>(snapshot.upscaler_mode))
      << "\","
      << "\"frame_interpolation_enabled\":"
      << (snapshot.frame_interpolation_enabled ? "true" : "false") << ','
      << "\"neural_optical_flow_enabled\":"
      << (snapshot.neural_optical_flow_enabled ? "true" : "false") << ','
      << "\"neural_optical_flow_active\":"
      << (snapshot.neural_optical_flow_active ? "true" : "false") << ','
      << "\"hdr_edr_enabled\":" << (snapshot.hdr_edr_enabled ? "true" : "false") << ','
      << "\"hdr_edr_active\":" << (snapshot.hdr_edr_active ? "true" : "false") << ','
      << "\"supports_neural_accelerators\":"
      << (snapshot.supports_neural_accelerators ? "true" : "false") << ','
      << "\"layer_attached\":" << (snapshot.layer_attached ? "true" : "false") << ','
      << "\"target_fps\":" << snapshot.target_fps << ','
      << "\"max_edr_headroom\":" << snapshot.max_edr_headroom << ','
      << "\"metalfx_spatial_passes\":" << snapshot.metalfx_spatial_passes << ','
      << "\"metalfx_temporal_passes\":" << snapshot.metalfx_temporal_passes << ','
      << "\"metalfx_interpolation_passes\":" << snapshot.metalfx_interpolation_passes << ','
      << "\"metalfx_optical_flow_passes\":" << snapshot.metalfx_optical_flow_passes << ','
      << "\"metalfx_last_spatial_gpu_ms\":" << snapshot.metalfx_last_spatial_gpu_ms << ','
      << "\"metalfx_last_temporal_gpu_ms\":" << snapshot.metalfx_last_temporal_gpu_ms << ','
      << "\"metalfx_last_interpolation_gpu_ms\":" << snapshot.metalfx_last_interpolation_gpu_ms
      << ',' << "\"metalfx_last_optical_flow_gpu_ms\":" << snapshot.metalfx_last_optical_flow_gpu_ms
      << ',' << "\"display_link_callbacks\":" << snapshot.display_link_callbacks << ','
      << "\"display_link_frames_presented\":" << snapshot.display_link_frames_presented << ','
      << "\"display_link_frame_interval_ms\":" << snapshot.display_link_frame_interval_ms << ','
      << "\"applied_patches\":" << snapshot.applied_patches << ','
      << "\"applied_patch_bytes\":" << snapshot.applied_patch_bytes << ','
      << "\"unimplemented_ordinals\":" << snapshot.unimplemented_ordinals << ','
      << "\"uptime_ms\":" << snapshot.uptime_ms << '}';
  return out.str();
}

std::string FormatTelemetrySummary(const TelemetrySnapshot& snapshot) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(2);
  out << "title=" << TitleProfile::FormatTitleId(snapshot.title_id)
      << " media=" << TitleProfile::FormatTitleId(snapshot.media_id)
      << " threads=" << snapshot.guest_threads_active << " funcs=" << snapshot.compiled_functions
      << " swaps=" << snapshot.swap_count << " vblanks=" << snapshot.vblank_count
      << " audio_frames=" << snapshot.audio_frames << " audio_ms=" << snapshot.audio_latency_ms
      << " xma_frames=" << snapshot.xma_frames_decoded
      << " controllers=" << snapshot.connected_controllers
      << " input_avg_us=" << snapshot.input_poll_avg_us
      << " guide=" << xello::hid::GuideButtonActionName(snapshot.guide_button_action)
      << " aot_warm=" << (snapshot.aot_warm_cache_loaded ? 1 : 0)
      << " aot_funcs=" << snapshot.aot_active_functions
      << " shader_cache=" << (snapshot.shader_archive_loaded ? 1 : 0) << " upscaler="
      << xello::gpu::metal4::UpscalerModeName(
             static_cast<xello::gpu::metal4::UpscalerMode>(snapshot.upscaler_mode))
      << " fi=" << (snapshot.frame_interpolation_enabled ? 1 : 0)
      << " nof=" << (snapshot.neural_optical_flow_active ? 1 : 0)
      << " edr=" << (snapshot.hdr_edr_active ? 1 : 0) << " fps_cap=" << snapshot.target_fps
      << " patches=" << snapshot.applied_patches << " (" << snapshot.applied_patch_bytes << " B)"
      << " unimpl_ordinals=" << snapshot.unimplemented_ordinals
      << " uptime_ms=" << snapshot.uptime_ms;
  return out.str();
}

}  // namespace xello::runtime
