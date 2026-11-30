// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/clock.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#if !defined(__aarch64__)
#error "X-Metal GuestClock requires ARM64 (CNTVCT_EL0 / CNTFRQ_EL0)."
#endif

namespace xmetal::base {

namespace {

constexpr std::uint64_t scale_ppm_unit = 1'000'000ULL;
constexpr double min_clock_scale = 0.001;
constexpr double max_clock_scale = 1000.0;

std::uint64_t ReadRawCntvctOrdered() noexcept {
  std::uint64_t value = 0;
  asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(value) : : "memory");
  return value;
}

std::uint64_t ReadRawCntfrq() noexcept {
  std::uint64_t freq = 0;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
  return freq;
}

double ClampScale(double scale) noexcept {
  if (!std::isfinite(scale) || scale <= 0.0) {
    return 1.0;
  }
  return std::clamp(scale, min_clock_scale, max_clock_scale);
}

std::uint64_t ScaleToPpm(double clamped_scale) noexcept {
  const auto ppm = static_cast<std::uint64_t>(std::llround(clamped_scale * scale_ppm_unit));
  return std::max<std::uint64_t>(ppm, 1ULL);
}

std::uint64_t CurrentWallClockFiletime() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto secs = std::chrono::duration_cast<std::chrono::seconds>(now);
  const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(now - secs);
  std::int64_t unix_sec = secs.count();
  std::int64_t sub_ns = nanos.count();
  if (sub_ns < 0) {
    --unix_sec;
    sub_ns += static_cast<std::int64_t>(nanoseconds_per_second);
  }
  return UnixSecondsToFiletime(unix_sec, static_cast<std::uint32_t>(sub_ns));
}

std::uint64_t EnforceMonotonicFloor(std::atomic<std::uint64_t>& floor_atomic,
                                    std::uint64_t candidate) noexcept {
  std::uint64_t prev = floor_atomic.load(std::memory_order_relaxed);
  while (candidate > prev) {
    if (floor_atomic.compare_exchange_weak(prev, candidate, std::memory_order_acq_rel,
                                           std::memory_order_relaxed)) {
      return candidate;
    }
  }
  return prev;
}

}  // namespace

std::uint64_t ScaleHostTicksToGuestTicks(std::uint64_t host_ticks, std::uint64_t host_freq,
                                         double scale) noexcept {
  if (host_freq == 0U || host_ticks == 0U) {
    return 0U;
  }
  const double clamped = ClampScale(scale);
  if (clamped == 1.0) {
    const __uint128_t num =
        static_cast<__uint128_t>(host_ticks) * static_cast<__uint128_t>(guest_tick_frequency_hz);
    return static_cast<std::uint64_t>(num / host_freq);
  }
  const std::uint64_t ppm = ScaleToPpm(clamped);
  const __uint128_t num = static_cast<__uint128_t>(host_ticks) * static_cast<__uint128_t>(ppm) *
                          static_cast<__uint128_t>(guest_tick_frequency_hz);
  const __uint128_t den =
      static_cast<__uint128_t>(host_freq) * static_cast<__uint128_t>(scale_ppm_unit);
  return static_cast<std::uint64_t>(num / den);
}

std::uint64_t ScaleHostTicksToNs(std::uint64_t host_ticks, std::uint64_t host_freq) noexcept {
  if (host_freq == 0U || host_ticks == 0U) {
    return 0U;
  }
  const __uint128_t num =
      static_cast<__uint128_t>(host_ticks) * static_cast<__uint128_t>(nanoseconds_per_second);
  return static_cast<std::uint64_t>(num / host_freq);
}

std::uint64_t UnixSecondsToFiletime(std::int64_t unix_seconds, std::uint32_t nanoseconds) noexcept {
  const auto sub_100ns = static_cast<std::uint64_t>(nanoseconds / 100U);
  if (unix_seconds >= 0) {
    return unix_to_filetime_epoch_offset +
           (static_cast<std::uint64_t>(unix_seconds) * filetime_ticks_per_second) + sub_100ns;
  }
  const auto abs_sec = static_cast<std::uint64_t>(-unix_seconds);
  const std::uint64_t delta = abs_sec * filetime_ticks_per_second;
  if (delta >= unix_to_filetime_epoch_offset) {
    return sub_100ns;
  }
  return (unix_to_filetime_epoch_offset - delta) + sub_100ns;
}

std::int64_t FiletimeToUnixSeconds(std::uint64_t filetime) noexcept {
  if (filetime >= unix_to_filetime_epoch_offset) {
    return static_cast<std::int64_t>((filetime - unix_to_filetime_epoch_offset) /
                                     filetime_ticks_per_second);
  }
  const std::uint64_t diff = unix_to_filetime_epoch_offset - filetime;
  return -static_cast<std::int64_t>((diff + filetime_ticks_per_second - 1ULL) /
                                    filetime_ticks_per_second);
}

std::uint64_t QueryHostCounter() noexcept {
  static std::atomic<std::uint64_t> monotonic_guard{0};
  const std::uint64_t raw = ReadRawCntvctOrdered();
  return EnforceMonotonicFloor(monotonic_guard, raw);
}

std::uint64_t QueryHostCounterFrequency() noexcept {
  static const std::uint64_t cached_freq = ReadRawCntfrq();
  return cached_freq;
}

GuestClock::GuestClock() noexcept
    : GuestClock(&QueryHostCounter, QueryHostCounterFrequency(), CurrentWallClockFiletime()) {}

GuestClock::GuestClock(CounterSource counter_source, std::uint64_t host_frequency_hz,
                       std::uint64_t initial_filetime) noexcept
    : counter_source_(counter_source != nullptr ? counter_source : &QueryHostCounter),
      host_frequency_hz_(host_frequency_hz != 0U ? host_frequency_hz
                                                 : QueryHostCounterFrequency()) {
  const std::uint64_t now = ReadCounter();
  start_host_counter_.store(now, std::memory_order_relaxed);
  epoch_.base_host_counter = now;
  epoch_.accumulated_scaled_ticks = 0;
  epoch_.filetime_anchor_scaled_ticks = 0;
  epoch_.filetime_anchor = initial_filetime;
  epoch_.scale_ppm = scale_ppm_unit;
  epoch_.scale = 1.0;
  epoch_.paused = false;
}

GuestClock& GuestClock::Global() noexcept {
  static GuestClock instance;
  return instance;
}

std::uint64_t GuestClock::ReadCounter() const noexcept {
  return counter_source_();
}

GuestClock::Snapshot GuestClock::ReadSnapshot() const noexcept {
  for (;;) {
    const std::uint64_t seq1 = seq_.load(std::memory_order_acquire);
    if ((seq1 & 1ULL) != 0ULL) {
      continue;
    }
    const EpochState copy = epoch_;
    // Ordered counter read executes strictly AFTER seq1 and epoch_ loads.
    const std::uint64_t host_now = ReadCounter();
    // Acquire fence ensures epoch_ and host_now complete BEFORE seq2 load on ARM64.
    std::atomic_thread_fence(std::memory_order_acquire);
    const std::uint64_t seq2 = seq_.load(std::memory_order_relaxed);
    if (seq1 == seq2) {
      return Snapshot{.epoch = copy, .host_counter = host_now};
    }
  }
}

__uint128_t GuestClock::ComputeTotalScaledTicks(const Snapshot& snap) const noexcept {
  __uint128_t total = snap.epoch.accumulated_scaled_ticks;
  if (!snap.epoch.paused && snap.host_counter > snap.epoch.base_host_counter) {
    const std::uint64_t delta = snap.host_counter - snap.epoch.base_host_counter;
    total += static_cast<__uint128_t>(delta) * static_cast<__uint128_t>(snap.epoch.scale_ppm);
  }
  return total;
}

std::uint64_t GuestClock::QueryGuestTickCount() noexcept {
  const Snapshot snap = ReadSnapshot();
  if (host_frequency_hz_ == 0U) {
    return last_guest_ticks_.load(std::memory_order_relaxed);
  }
  const __uint128_t total_scaled = ComputeTotalScaledTicks(snap);
  const __uint128_t den =
      static_cast<__uint128_t>(host_frequency_hz_) * static_cast<__uint128_t>(scale_ppm_unit);
  const auto ticks = static_cast<std::uint64_t>(
      (total_scaled * static_cast<__uint128_t>(guest_tick_frequency_hz)) / den);
  return EnforceMonotonicFloor(last_guest_ticks_, ticks);
}

std::uint64_t GuestClock::QueryHostUptimeNs() noexcept {
  const std::uint64_t now = ReadCounter();
  const std::uint64_t start = start_host_counter_.load(std::memory_order_acquire);
  const std::uint64_t delta = (now > start) ? (now - start) : 0ULL;
  const std::uint64_t ns = ScaleHostTicksToNs(delta, host_frequency_hz_);
  return EnforceMonotonicFloor(last_host_uptime_ns_, ns);
}

std::uint64_t GuestClock::QueryGuestSystemTime() noexcept {
  const Snapshot snap = ReadSnapshot();
  if (host_frequency_hz_ == 0U) {
    return snap.epoch.filetime_anchor;
  }
  const __uint128_t total_scaled = ComputeTotalScaledTicks(snap);
  const __uint128_t elapsed_scaled = (total_scaled > snap.epoch.filetime_anchor_scaled_ticks)
                                         ? (total_scaled - snap.epoch.filetime_anchor_scaled_ticks)
                                         : static_cast<__uint128_t>(0);
  const __uint128_t den =
      static_cast<__uint128_t>(host_frequency_hz_) * static_cast<__uint128_t>(scale_ppm_unit);
  const auto delta_ft = static_cast<std::uint64_t>(
      (elapsed_scaled * static_cast<__uint128_t>(filetime_ticks_per_second)) / den);
  return snap.epoch.filetime_anchor + delta_ft;
}

void GuestClock::SetPaused(bool paused) noexcept {
  std::scoped_lock lock(writer_mutex_);
  if (epoch_.paused == paused) {
    return;
  }
  const std::uint64_t now = ReadCounter();
  const std::uint64_t seq = seq_.load(std::memory_order_relaxed);
  seq_.store(seq + 1ULL, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);

  if (!epoch_.paused && now > epoch_.base_host_counter) {
    epoch_.accumulated_scaled_ticks += static_cast<__uint128_t>(now - epoch_.base_host_counter) *
                                       static_cast<__uint128_t>(epoch_.scale_ppm);
  }
  epoch_.base_host_counter = now;
  epoch_.paused = paused;

  seq_.store(seq + 2ULL, std::memory_order_release);
}

bool GuestClock::IsPaused() const noexcept {
  return ReadSnapshot().epoch.paused;
}

void GuestClock::SetScale(double scale) noexcept {
  const double clamped = ClampScale(scale);
  const std::uint64_t new_ppm = ScaleToPpm(clamped);

  std::scoped_lock lock(writer_mutex_);
  if (epoch_.scale_ppm == new_ppm && epoch_.scale == clamped) {
    return;
  }
  const std::uint64_t now = ReadCounter();
  const std::uint64_t seq = seq_.load(std::memory_order_relaxed);
  seq_.store(seq + 1ULL, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);

  if (!epoch_.paused && now > epoch_.base_host_counter) {
    epoch_.accumulated_scaled_ticks += static_cast<__uint128_t>(now - epoch_.base_host_counter) *
                                       static_cast<__uint128_t>(epoch_.scale_ppm);
  }
  epoch_.base_host_counter = now;
  epoch_.scale = clamped;
  epoch_.scale_ppm = new_ppm;

  seq_.store(seq + 2ULL, std::memory_order_release);
}

double GuestClock::GetScale() const noexcept {
  return ReadSnapshot().epoch.scale;
}

void GuestClock::SetGuestSystemTimeBase(std::uint64_t filetime) noexcept {
  std::scoped_lock lock(writer_mutex_);
  const std::uint64_t now = ReadCounter();
  const std::uint64_t seq = seq_.load(std::memory_order_relaxed);
  seq_.store(seq + 1ULL, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);

  if (!epoch_.paused && now > epoch_.base_host_counter) {
    epoch_.accumulated_scaled_ticks += static_cast<__uint128_t>(now - epoch_.base_host_counter) *
                                       static_cast<__uint128_t>(epoch_.scale_ppm);
  }
  epoch_.base_host_counter = now;
  epoch_.filetime_anchor_scaled_ticks = epoch_.accumulated_scaled_ticks;
  epoch_.filetime_anchor = filetime;

  seq_.store(seq + 2ULL, std::memory_order_release);
}

void GuestClock::Reset() noexcept {
  std::scoped_lock lock(writer_mutex_);
  const std::uint64_t now = ReadCounter();
  const std::uint64_t seq = seq_.load(std::memory_order_relaxed);
  seq_.store(seq + 1ULL, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_release);

  start_host_counter_.store(now, std::memory_order_release);
  epoch_.base_host_counter = now;
  epoch_.accumulated_scaled_ticks = 0;
  epoch_.filetime_anchor_scaled_ticks = 0;
  epoch_.filetime_anchor = CurrentWallClockFiletime();
  epoch_.scale_ppm = scale_ppm_unit;
  epoch_.scale = 1.0;
  epoch_.paused = false;
  last_guest_ticks_.store(0ULL, std::memory_order_relaxed);
  last_host_uptime_ns_.store(0ULL, std::memory_order_relaxed);

  seq_.store(seq + 2ULL, std::memory_order_release);
}

std::uint64_t QueryGuestTickCount() noexcept {
  return GuestClock::Global().QueryGuestTickCount();
}

std::uint64_t QueryHostUptimeNs() noexcept {
  return GuestClock::Global().QueryHostUptimeNs();
}

std::uint64_t QueryGuestSystemTime() noexcept {
  return GuestClock::Global().QueryGuestSystemTime();
}

void SetGuestClockPaused(bool paused) noexcept {
  GuestClock::Global().SetPaused(paused);
}

bool IsGuestClockPaused() noexcept {
  return GuestClock::Global().IsPaused();
}

void SetGuestClockScale(double scale) noexcept {
  GuestClock::Global().SetScale(scale);
}

double GetGuestClockScale() noexcept {
  return GuestClock::Global().GetScale();
}

void SetGuestSystemTimeBase(std::uint64_t filetime) noexcept {
  GuestClock::Global().SetGuestSystemTimeBase(filetime);
}

}  // namespace xmetal::base
