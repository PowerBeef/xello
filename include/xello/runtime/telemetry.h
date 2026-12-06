// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/gc_driver.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace xello::cpu::aot {
class AotCacheManager;
}  // namespace xello::cpu::aot

namespace xello::gpu {
class IGraphicsSystem;
}  // namespace xello::gpu

namespace xello::apu {
class IAudioSystem;
}  // namespace xello::apu

namespace xello::hid {
class IInputSystem;
}  // namespace xello::hid

namespace xello::runtime {

// Structured point-in-time runtime counters for CLI harnesses, HUD overlays, and bridge snapshots.
struct TelemetrySnapshot {
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  std::uint32_t guest_threads_active = 0U;
  std::uint64_t compiled_functions = 0U;
  std::uint64_t swap_count = 0U;
  std::uint64_t vblank_count = 0U;
  std::uint64_t audio_frames = 0U;
  std::uint64_t applied_patches = 0U;
  std::uint64_t applied_patch_bytes = 0U;
  std::uint64_t unimplemented_ordinals = 0U;
  std::uint64_t uptime_ms = 0U;

  // Live Phase 6 APU telemetry (populated when an IAudioSystem is attached).
  double audio_latency_ms = 0.0;
  std::uint64_t audio_underruns = 0U;
  std::uint64_t audio_overruns = 0U;
  std::uint64_t audio_frames_rendered = 0U;
  std::uint32_t xma_contexts_active = 0U;
  std::uint64_t xma_packets_decoded = 0U;
  std::uint64_t xma_frames_decoded = 0U;
  std::uint32_t xma_muted_contexts = 0U;
  bool audio_workgroup_joined = false;
  bool audio_work_interval_active = false;

  // Live Phase 6 HID telemetry (populated when an IInputSystem is attached).
  std::uint32_t connected_controllers = 0U;
  double input_poll_avg_us = 0.0;
  double input_poll_max_us = 0.0;
  xello::hid::GuideButtonAction guide_button_action = xello::hid::GuideButtonAction::kUnknown;

  // Live Phase 8 Tier-2 AOT cache telemetry (populated when AotCacheManager is attached).
  bool aot_enabled = false;
  bool aot_warm_cache_loaded = false;
  std::uint64_t aot_warm_loaded_functions = 0U;
  std::uint64_t aot_active_functions = 0U;
  std::uint64_t aot_background_compiled_functions = 0U;
  std::uint64_t aot_warm_boot_wx_toggles = 0U;
  std::uint64_t aot_gameplay_wx_toggles = 0U;
  std::uint64_t aot_smc_invalidations = 0U;
  double aot_warm_load_ms = 0.0;

  // Live Phase 8 Persistent MTL4Archive shader cache telemetry.
  bool shader_archive_enabled = false;
  bool shader_archive_loaded = false;
  double shader_archive_load_ms = 0.0;
  std::uint64_t shader_archive_lookup_compiles = 0U;
  std::uint64_t shader_archive_flush_count = 0U;
  std::uint64_t shader_archive_bytes_on_disk = 0U;
  std::uint64_t shader_archive_corrupt_recoveries = 0U;

  // Live Phase 8 & Sprint 12 MetalFX 4.1, Neural Optical Flow, ProMotion VRR & Native EDR/HDR.
  std::uint8_t upscaler_mode = 1U;  // 0=none, 1=spatial, 2=temporal
  bool frame_interpolation_enabled = false;
  bool neural_optical_flow_enabled = false;
  bool neural_optical_flow_active = false;
  bool hdr_edr_enabled = true;
  bool hdr_edr_active = false;
  bool supports_neural_accelerators = false;
  bool layer_attached = false;
  std::uint32_t target_fps = 120U;
  float max_edr_headroom = 1.0F;
  std::uint64_t metalfx_spatial_passes = 0U;
  std::uint64_t metalfx_temporal_passes = 0U;
  std::uint64_t metalfx_interpolation_passes = 0U;
  std::uint64_t metalfx_optical_flow_passes = 0U;
  double metalfx_last_spatial_gpu_ms = 0.0;
  double metalfx_last_temporal_gpu_ms = 0.0;
  double metalfx_last_interpolation_gpu_ms = 0.0;
  double metalfx_last_optical_flow_gpu_ms = 0.0;
  std::uint64_t display_link_callbacks = 0U;
  std::uint64_t display_link_frames_presented = 0U;
  double display_link_frame_interval_ms = 0.0;

  [[nodiscard]] constexpr bool operator==(const TelemetrySnapshot&) const noexcept = default;
};

// Lock-free atomic counter collector publishing TelemetrySnapshot values.
class TelemetryCollector {
 public:
  TelemetryCollector() noexcept;

  void Reset(std::uint32_t title_id = 0U, std::uint32_t media_id = 0U) noexcept;
  void SetTitleInfo(std::uint32_t title_id, std::uint32_t media_id) noexcept;

  void SetGuestThreadsActive(std::uint32_t count) noexcept;
  void IncrementGuestThreadsActive() noexcept;
  void DecrementGuestThreadsActive() noexcept;

  void SetCompiledFunctions(std::uint64_t count) noexcept;
  void IncrementCompiledFunctions(std::uint64_t delta = 1U) noexcept;

  void SetSwapCount(std::uint64_t count) noexcept;
  void IncrementSwapCount(std::uint64_t delta = 1U) noexcept;

  void SetVBlankCount(std::uint64_t count) noexcept;
  void IncrementVBlankCount(std::uint64_t delta = 1U) noexcept;

  void SetAudioFrames(std::uint64_t count) noexcept;
  void IncrementAudioFrames(std::uint64_t delta = 1U) noexcept;

  void SetAppliedPatches(std::uint64_t count, std::uint64_t bytes = 0U) noexcept;
  void AddAppliedPatches(std::uint64_t count, std::uint64_t bytes = 0U) noexcept;

  void SetUnimplementedOrdinals(std::uint64_t count) noexcept;
  void IncrementUnimplementedOrdinals(std::uint64_t delta = 1U) noexcept;

  // Captures an atomic TelemetrySnapshot; when graphics, audio, input, or aot_cache pointers are
  // supplied, pulls live swap_count / vblank_count / APU / HID / Phase 8 metrics directly from
  // those subsystems.
  [[nodiscard]] TelemetrySnapshot Capture(
      const xello::gpu::IGraphicsSystem* graphics = nullptr,
      const xello::apu::IAudioSystem* audio = nullptr,
      const xello::hid::IInputSystem* input = nullptr,
      const xello::cpu::aot::AotCacheManager* aot_cache = nullptr) const noexcept;

 private:
  std::atomic<std::uint32_t> title_id_{0U};
  std::atomic<std::uint32_t> media_id_{0U};
  std::atomic<std::uint32_t> guest_threads_active_{0U};
  std::atomic<std::uint64_t> compiled_functions_{0U};
  std::atomic<std::uint64_t> swap_count_{0U};
  std::atomic<std::uint64_t> vblank_count_{0U};
  std::atomic<std::uint64_t> audio_frames_{0U};
  std::atomic<std::uint64_t> applied_patches_{0U};
  std::atomic<std::uint64_t> applied_patch_bytes_{0U};
  std::atomic<std::uint64_t> unimplemented_ordinals_{0U};
  std::atomic<std::uint64_t> start_uptime_ns_{0U};
};

[[nodiscard]] std::string FormatTelemetryJson(const TelemetrySnapshot& snapshot);
[[nodiscard]] std::string FormatTelemetrySummary(const TelemetrySnapshot& snapshot);

}  // namespace xello::runtime
