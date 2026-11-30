// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/runtime/telemetry.h"

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/clock.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/hid/input_system.h"
#include "xmetal/hid/mac_input_system.h"
#include "xmetal/runtime/title_profile.h"

#include <iomanip>
#include <sstream>

namespace xmetal::runtime {

namespace {

constexpr std::uint64_t ns_per_ms = 1'000'000ULL;

}  // namespace

TelemetryCollector::TelemetryCollector() noexcept
    : start_uptime_ns_(xmetal::base::QueryHostUptimeNs()) {}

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
  start_uptime_ns_.store(xmetal::base::QueryHostUptimeNs(), std::memory_order_release);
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
    const xmetal::gpu::IGraphicsSystem* graphics, const xmetal::apu::IAudioSystem* audio,
    const xmetal::hid::IInputSystem* input) const noexcept {
  const std::uint64_t now_ns = xmetal::base::QueryHostUptimeNs();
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
  if (audio != nullptr) {
    const xmetal::apu::AudioTelemetry apu_telem = audio->CaptureTelemetry();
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
    if (const auto* mac_input = dynamic_cast<const xmetal::hid::MacInputSystem*>(input);
        mac_input != nullptr) {
      snap.connected_controllers = mac_input->ConnectedUserCount();
      const xmetal::hid::InputLatencyStats lat = mac_input->GetLatencyStats();
      snap.input_poll_avg_us = lat.avg_poll_duration_us();
      snap.input_poll_max_us = lat.max_poll_duration_us();
      try {
        snap.guide_button_action = mac_input->QueryGuideButtonSetting();
      } catch (...) {
        snap.guide_button_action = xmetal::hid::GuideButtonAction::kUnknown;
      }
    } else if (const auto* null_input = dynamic_cast<const xmetal::hid::NullInputSystem*>(input);
               null_input != nullptr) {
      std::uint32_t connected = 0U;
      for (std::uint32_t i = 0U; i < xmetal::hid::max_input_users; ++i) {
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
      << xmetal::hid::GuideButtonActionName(snapshot.guide_button_action) << "\","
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
      << " guide=" << xmetal::hid::GuideButtonActionName(snapshot.guide_button_action)
      << " patches=" << snapshot.applied_patches << " (" << snapshot.applied_patch_bytes << " B)"
      << " unimpl_ordinals=" << snapshot.unimplemented_ordinals
      << " uptime_ms=" << snapshot.uptime_ms;
  return out.str();
}

}  // namespace xmetal::runtime
