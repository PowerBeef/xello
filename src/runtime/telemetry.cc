// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/runtime/telemetry.h"

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/clock.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/runtime/title_profile.h"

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
    const xmetal::gpu::IGraphicsSystem* graphics,
    const xmetal::apu::IAudioSystem* audio) const noexcept {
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
  snap.audio_frames = (audio != nullptr) ? audio->frames_submitted()
                                         : audio_frames_.load(std::memory_order_relaxed);
  snap.applied_patches = applied_patches_.load(std::memory_order_relaxed);
  snap.applied_patch_bytes = applied_patch_bytes_.load(std::memory_order_relaxed);
  snap.unimplemented_ordinals = unimplemented_ordinals_.load(std::memory_order_relaxed);
  snap.uptime_ms = elapsed_ns / ns_per_ms;
  return snap;
}

std::string FormatTelemetryJson(const TelemetrySnapshot& snapshot) {
  std::ostringstream out;
  out << '{' << R"("title_id":")" << TitleProfile::FormatTitleId(snapshot.title_id) << "\","
      << R"("media_id":")" << TitleProfile::FormatTitleId(snapshot.media_id) << "\","
      << "\"guest_threads_active\":" << snapshot.guest_threads_active << ','
      << "\"compiled_functions\":" << snapshot.compiled_functions << ','
      << "\"swap_count\":" << snapshot.swap_count << ','
      << "\"vblank_count\":" << snapshot.vblank_count << ','
      << "\"audio_frames\":" << snapshot.audio_frames << ','
      << "\"applied_patches\":" << snapshot.applied_patches << ','
      << "\"applied_patch_bytes\":" << snapshot.applied_patch_bytes << ','
      << "\"unimplemented_ordinals\":" << snapshot.unimplemented_ordinals << ','
      << "\"uptime_ms\":" << snapshot.uptime_ms << '}';
  return out.str();
}

std::string FormatTelemetrySummary(const TelemetrySnapshot& snapshot) {
  std::ostringstream out;
  out << "title=" << TitleProfile::FormatTitleId(snapshot.title_id)
      << " media=" << TitleProfile::FormatTitleId(snapshot.media_id)
      << " threads=" << snapshot.guest_threads_active << " funcs=" << snapshot.compiled_functions
      << " swaps=" << snapshot.swap_count << " vblanks=" << snapshot.vblank_count
      << " audio_frames=" << snapshot.audio_frames << " patches=" << snapshot.applied_patches
      << " (" << snapshot.applied_patch_bytes << " B)"
      << " unimpl_ordinals=" << snapshot.unimplemented_ordinals
      << " uptime_ms=" << snapshot.uptime_ms;
  return out.str();
}

}  // namespace xmetal::runtime
