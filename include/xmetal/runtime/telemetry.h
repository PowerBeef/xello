// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/hid/gc_driver.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace xmetal::gpu {
class IGraphicsSystem;
}  // namespace xmetal::gpu

namespace xmetal::apu {
class IAudioSystem;
}  // namespace xmetal::apu

namespace xmetal::hid {
class IInputSystem;
}  // namespace xmetal::hid

namespace xmetal::runtime {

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
  xmetal::hid::GuideButtonAction guide_button_action = xmetal::hid::GuideButtonAction::kUnknown;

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

  // Captures an atomic TelemetrySnapshot; when graphics, audio, or input pointers are supplied,
  // pulls live swap_count / vblank_count / APU / HID metrics directly from those subsystems.
  [[nodiscard]] TelemetrySnapshot Capture(
      const xmetal::gpu::IGraphicsSystem* graphics = nullptr,
      const xmetal::apu::IAudioSystem* audio = nullptr,
      const xmetal::hid::IInputSystem* input = nullptr) const noexcept;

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

}  // namespace xmetal::runtime
