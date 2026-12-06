// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>

#if !defined(__aarch64__)
#error "Xello GuestClock requires ARM64 (CNTVCT_EL0 / CNTFRQ_EL0)."
#endif

namespace xello::base {

namespace {

static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
              "GuestClock atomic epoch fields must be lock-free on ARM64");
static_assert(std::atomic<std::uint8_t>::is_always_lock_free,
              "GuestClock atomic paused flag must be lock-free on ARM64");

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

constexpr __uint128_t PackU128(std::uint64_t hi, std::uint64_t lo) noexcept {
  return (static_cast<__uint128_t>(hi) << 64U) | static_cast<__uint128_t>(lo);
}

constexpr std::uint64_t U128Low(__uint128_t value) noexcept {
  return static_cast<std::uint64_t>(value);
}

constexpr std::uint64_t U128High(__uint128_t value) noexcept {
  return static_cast<std::uint64_t>(value >> 64U);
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
  std::uint64_t prev = floor_atomic.load(std::memory_order_acquire);
  while (candidate > prev) {
    if (floor_atomic.compare_exchange_weak(prev, candidate, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
      return candidate;
    }
  }
  return prev;
}

// [P1-BASE-07]: Dekker-ordered reader-side guard against concurrent Reset() /
// SetGuestSystemTimeBase(). Readers increment `floor_writers_` with seq_cst BEFORE checking
// `seq_ == expected_seq`, while Reset() / SetGuestSystemTimeBase() increment `seq_` to odd with
// seq_cst BEFORE spinning until `floor_writers_ == 0`. Thus ZERO pre-Reset readers can ever
// execute a monotonic floor CAS after Reset() zeroes `last_*`.
bool TryEnforceMonotonicFloor(std::atomic<std::uint64_t>& floor_writers,
                              const std::atomic<std::uint64_t>& seq_atomic,
                              std::uint64_t expected_seq, std::atomic<std::uint64_t>& floor_atomic,
                              std::uint64_t candidate, std::uint64_t* out_floored) noexcept {
  floor_writers.fetch_add(1ULL, std::memory_order_seq_cst);
  const bool valid = (seq_atomic.load(std::memory_order_acquire) == expected_seq);
  std::uint64_t floored = candidate;
  if (valid) {
    floored = EnforceMonotonicFloor(floor_atomic, candidate);
  }
  floor_writers.fetch_sub(1ULL, std::memory_order_release);
  if (!valid) {
    return false;
  }
  *out_floored = floored;
  return true;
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
  // ISB + MRS CNTVCT_EL0 is architecturally monotonic across all Apple Silicon CPU clusters;
  // zero global atomic CAS contention on the clock hot path.
  return ReadRawCntvctOrdered();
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
  writer_epoch_.base_host_counter = now;
  writer_epoch_.accumulated_scaled_ticks = 0;
  writer_epoch_.filetime_anchor_scaled_ticks = 0;
  writer_epoch_.filetime_anchor = initial_filetime;
  writer_epoch_.scale_ppm = scale_ppm_unit;
  writer_epoch_.scale = 1.0;
  writer_epoch_.system_time_gen = 0;
  writer_epoch_.paused = false;
  StoreEpochRelaxed(writer_epoch_);
}

GuestClock& GuestClock::Global() noexcept {
  static GuestClock instance;
  return instance;
}

std::uint64_t GuestClock::ReadCounter() const noexcept {
  return counter_source_();
}

void GuestClock::StoreEpochRelaxed(const EpochState& state) noexcept {
  epoch_.base_host_counter.store(state.base_host_counter, std::memory_order_relaxed);
  epoch_.accumulated_scaled_lo.store(U128Low(state.accumulated_scaled_ticks),
                                     std::memory_order_relaxed);
  epoch_.accumulated_scaled_hi.store(U128High(state.accumulated_scaled_ticks),
                                     std::memory_order_relaxed);
  epoch_.filetime_anchor_scaled_lo.store(U128Low(state.filetime_anchor_scaled_ticks),
                                         std::memory_order_relaxed);
  epoch_.filetime_anchor_scaled_hi.store(U128High(state.filetime_anchor_scaled_ticks),
                                         std::memory_order_relaxed);
  epoch_.filetime_anchor.store(state.filetime_anchor, std::memory_order_relaxed);
  epoch_.scale_ppm.store(state.scale_ppm, std::memory_order_relaxed);
  epoch_.scale_bits.store(std::bit_cast<std::uint64_t>(state.scale), std::memory_order_relaxed);
  epoch_.system_time_gen.store(state.system_time_gen, std::memory_order_relaxed);
  epoch_.paused.store(state.paused ? 1U : 0U, std::memory_order_relaxed);

  // CPU-OPT-9: Precompute exact floor(accumulated_scaled_ticks * 133 / 1,000,000) without 128-bit
  // overflow so inline JIT mftb computes ((acc_133 + delta * 133) >> 6) with zero drift!
  const __uint128_t acc_q = state.accumulated_scaled_ticks / scale_ppm_unit;
  const __uint128_t acc_r = state.accumulated_scaled_ticks % scale_ppm_unit;
  const __uint128_t acc_133 =
      (acc_q * guest_tick_ratio_num) + ((acc_r * guest_tick_ratio_num) / scale_ppm_unit);
  const bool fast_ok = !state.paused && state.scale_ppm == scale_ppm_unit &&
                       counter_source_ == &QueryHostCounter &&
                       host_frequency_hz_ == apple_silicon_cntfrq_hz;
  fast_inline_.base_host_counter.store(state.base_host_counter, std::memory_order_relaxed);
  fast_inline_.acc_133_lo.store(U128Low(acc_133), std::memory_order_relaxed);
  fast_inline_.acc_133_hi.store(U128High(acc_133), std::memory_order_relaxed);
  fast_inline_.fast_inline_ok.store(fast_ok ? 1U : 0U, std::memory_order_relaxed);
}

GuestClock::Snapshot GuestClock::ReadSnapshot() const noexcept {
  for (;;) {
    const std::uint64_t seq1 = seq_.load(std::memory_order_acquire);
    if ((seq1 & 1ULL) != 0ULL) {
      asm volatile("yield" ::: "memory");
      continue;
    }

    EpochState copy{};
    copy.base_host_counter = epoch_.base_host_counter.load(std::memory_order_relaxed);
    const std::uint64_t acc_lo = epoch_.accumulated_scaled_lo.load(std::memory_order_relaxed);
    const std::uint64_t acc_hi = epoch_.accumulated_scaled_hi.load(std::memory_order_relaxed);
    copy.accumulated_scaled_ticks = PackU128(acc_hi, acc_lo);
    const std::uint64_t ft_lo = epoch_.filetime_anchor_scaled_lo.load(std::memory_order_relaxed);
    const std::uint64_t ft_hi = epoch_.filetime_anchor_scaled_hi.load(std::memory_order_relaxed);
    copy.filetime_anchor_scaled_ticks = PackU128(ft_hi, ft_lo);
    copy.filetime_anchor = epoch_.filetime_anchor.load(std::memory_order_relaxed);
    copy.scale_ppm = epoch_.scale_ppm.load(std::memory_order_relaxed);
    copy.scale = std::bit_cast<double>(epoch_.scale_bits.load(std::memory_order_relaxed));
    copy.system_time_gen = epoch_.system_time_gen.load(std::memory_order_relaxed);
    copy.paused = epoch_.paused.load(std::memory_order_relaxed) != 0U;

    // Ordered counter read executes strictly AFTER seq1 and atomic epoch loads.
    const std::uint64_t host_now = ReadCounter();
    // Acquire fence ensures atomic epoch loads & host_now complete BEFORE seq2 load on ARM64.
    std::atomic_thread_fence(std::memory_order_acquire);
    const std::uint64_t seq2 = seq_.load(std::memory_order_relaxed);
    if (seq1 == seq2) {
      return Snapshot{.epoch = copy, .host_counter = host_now, .seq = seq1};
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
  for (;;) {
    const Snapshot snap = ReadSnapshot();
    if (host_frequency_hz_ == 0U) {
      return last_guest_ticks_.load(std::memory_order_acquire);
    }
    const __uint128_t total_scaled = ComputeTotalScaledTicks(snap);
    const __uint128_t den =
        static_cast<__uint128_t>(host_frequency_hz_) * static_cast<__uint128_t>(scale_ppm_unit);
    const auto ticks = static_cast<std::uint64_t>(
        (total_scaled * static_cast<__uint128_t>(guest_tick_frequency_hz)) / den);

    // [P1-BASE-07]: Dekker-ordered guard guarantees a pre-Reset() snapshot can never poison
    // last_guest_ticks_ after Reset() zeroes the monotonic floor.
    std::uint64_t floored = 0ULL;
    if (!TryEnforceMonotonicFloor(floor_writers_, seq_, snap.seq, last_guest_ticks_, ticks,
                                  &floored)) {
      continue;
    }
    return floored;
  }
}

std::uint64_t GuestClock::QueryHostUptimeNs() noexcept {
  for (;;) {
    const std::uint64_t seq1 = seq_.load(std::memory_order_acquire);
    if ((seq1 & 1ULL) != 0ULL) {
      asm volatile("yield" ::: "memory");
      continue;
    }
    const std::uint64_t start = start_host_counter_.load(std::memory_order_relaxed);
    const std::uint64_t now = ReadCounter();
    std::atomic_thread_fence(std::memory_order_acquire);
    if (seq_.load(std::memory_order_relaxed) != seq1) {
      continue;
    }
    const std::uint64_t delta = (now > start) ? (now - start) : 0ULL;
    const std::uint64_t ns = ScaleHostTicksToNs(delta, host_frequency_hz_);
    std::uint64_t floored = 0ULL;
    if (!TryEnforceMonotonicFloor(floor_writers_, seq_, seq1, last_host_uptime_ns_, ns, &floored)) {
      continue;
    }
    return floored;
  }
}

std::uint64_t GuestClock::QueryGuestSystemTime() noexcept {
  for (;;) {
    const Snapshot snap = ReadSnapshot();
    std::uint64_t candidate = snap.epoch.filetime_anchor;
    if (host_frequency_hz_ != 0U) {
      const __uint128_t total_scaled = ComputeTotalScaledTicks(snap);
      const __uint128_t elapsed_scaled =
          (total_scaled > snap.epoch.filetime_anchor_scaled_ticks)
              ? (total_scaled - snap.epoch.filetime_anchor_scaled_ticks)
              : static_cast<__uint128_t>(0);
      const __uint128_t den =
          static_cast<__uint128_t>(host_frequency_hz_) * static_cast<__uint128_t>(scale_ppm_unit);
      const auto delta_ft = static_cast<std::uint64_t>(
          (elapsed_scaled * static_cast<__uint128_t>(filetime_ticks_per_second)) / den);
      candidate = snap.epoch.filetime_anchor + delta_ft;
    }

    if (snap.epoch.system_time_gen != system_time_gen_.load(std::memory_order_acquire)) {
      continue;
    }
    std::uint64_t floored = 0ULL;
    if (!TryEnforceMonotonicFloor(floor_writers_, seq_, snap.seq, last_guest_system_time_,
                                  candidate, &floored)) {
      continue;
    }
    return floored;
  }
}

void GuestClock::SetPaused(bool paused) noexcept {
  std::scoped_lock lock(writer_mutex_);
  if (writer_epoch_.paused == paused) {
    return;
  }
  const std::uint64_t seq = seq_.fetch_add(1ULL, std::memory_order_acq_rel);
  (void)fast_inline_.seq.fetch_add(1ULL, std::memory_order_acq_rel);
  fast_inline_.fast_inline_ok.store(0U, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  const std::uint64_t now = ReadCounter();
  if (!writer_epoch_.paused && now > writer_epoch_.base_host_counter) {
    writer_epoch_.accumulated_scaled_ticks +=
        static_cast<__uint128_t>(now - writer_epoch_.base_host_counter) *
        static_cast<__uint128_t>(writer_epoch_.scale_ppm);
  }
  writer_epoch_.base_host_counter = now;
  writer_epoch_.paused = paused;
  StoreEpochRelaxed(writer_epoch_);

  seq_.store(seq + 2ULL, std::memory_order_release);
  fast_inline_.seq.store(seq + 2ULL, std::memory_order_release);
}

bool GuestClock::IsPaused() const noexcept {
  return ReadSnapshot().epoch.paused;
}

void GuestClock::SetScale(double scale) noexcept {
  const double clamped = ClampScale(scale);
  const std::uint64_t new_ppm = ScaleToPpm(clamped);

  std::scoped_lock lock(writer_mutex_);
  if (writer_epoch_.scale_ppm == new_ppm && writer_epoch_.scale == clamped) {
    return;
  }
  const std::uint64_t seq = seq_.fetch_add(1ULL, std::memory_order_acq_rel);
  (void)fast_inline_.seq.fetch_add(1ULL, std::memory_order_acq_rel);
  fast_inline_.fast_inline_ok.store(0U, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  const std::uint64_t now = ReadCounter();
  if (!writer_epoch_.paused && now > writer_epoch_.base_host_counter) {
    writer_epoch_.accumulated_scaled_ticks +=
        static_cast<__uint128_t>(now - writer_epoch_.base_host_counter) *
        static_cast<__uint128_t>(writer_epoch_.scale_ppm);
  }
  writer_epoch_.base_host_counter = now;
  writer_epoch_.scale = clamped;
  writer_epoch_.scale_ppm = new_ppm;
  StoreEpochRelaxed(writer_epoch_);

  seq_.store(seq + 2ULL, std::memory_order_release);
  fast_inline_.seq.store(seq + 2ULL, std::memory_order_release);
}

double GuestClock::GetScale() const noexcept {
  return ReadSnapshot().epoch.scale;
}

void GuestClock::SetGuestSystemTimeBase(std::uint64_t filetime) noexcept {
  std::scoped_lock lock(writer_mutex_);
  const std::uint64_t seq = seq_.fetch_add(1ULL, std::memory_order_seq_cst);
  (void)fast_inline_.seq.fetch_add(1ULL, std::memory_order_acq_rel);
  fast_inline_.fast_inline_ok.store(0U, std::memory_order_relaxed);
  while (floor_writers_.load(std::memory_order_acquire) != 0ULL) {
    asm volatile("yield" ::: "memory");
  }

  const std::uint64_t now = ReadCounter();
  if (!writer_epoch_.paused && now > writer_epoch_.base_host_counter) {
    writer_epoch_.accumulated_scaled_ticks +=
        static_cast<__uint128_t>(now - writer_epoch_.base_host_counter) *
        static_cast<__uint128_t>(writer_epoch_.scale_ppm);
  }
  writer_epoch_.base_host_counter = now;
  writer_epoch_.filetime_anchor_scaled_ticks = writer_epoch_.accumulated_scaled_ticks;
  writer_epoch_.filetime_anchor = filetime;
  ++writer_epoch_.system_time_gen;
  system_time_gen_.store(writer_epoch_.system_time_gen, std::memory_order_release);
  StoreEpochRelaxed(writer_epoch_);
  last_guest_system_time_.store(filetime, std::memory_order_release);

  seq_.store(seq + 2ULL, std::memory_order_release);
  fast_inline_.seq.store(seq + 2ULL, std::memory_order_release);
}

void GuestClock::Reset() noexcept {
  std::scoped_lock lock(writer_mutex_);
  // [P1-BASE-07]: Enter odd seqlock window via fetch_add(1, seq_cst) and drain all in-flight
  // monotonic-floor writers before zeroing last_* so pre-Reset snapshots can never poison
  // post-Reset floors.
  const std::uint64_t seq = seq_.fetch_add(1ULL, std::memory_order_seq_cst);
  (void)fast_inline_.seq.fetch_add(1ULL, std::memory_order_acq_rel);
  fast_inline_.fast_inline_ok.store(0U, std::memory_order_relaxed);
  while (floor_writers_.load(std::memory_order_acquire) != 0ULL) {
    asm volatile("yield" ::: "memory");
  }

  const std::uint64_t now = ReadCounter();
  const std::uint64_t wall_ft = CurrentWallClockFiletime();
  start_host_counter_.store(now, std::memory_order_release);
  writer_epoch_.base_host_counter = now;
  writer_epoch_.accumulated_scaled_ticks = 0;
  writer_epoch_.filetime_anchor_scaled_ticks = 0;
  writer_epoch_.filetime_anchor = wall_ft;
  writer_epoch_.scale_ppm = scale_ppm_unit;
  writer_epoch_.scale = 1.0;
  writer_epoch_.paused = false;
  ++writer_epoch_.system_time_gen;
  system_time_gen_.store(writer_epoch_.system_time_gen, std::memory_order_release);
  StoreEpochRelaxed(writer_epoch_);
  last_guest_ticks_.store(0ULL, std::memory_order_release);
  last_host_uptime_ns_.store(0ULL, std::memory_order_release);
  last_guest_system_time_.store(0ULL, std::memory_order_release);

  seq_.store(seq + 2ULL, std::memory_order_release);
  fast_inline_.seq.store(seq + 2ULL, std::memory_order_release);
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

}  // namespace xello::base
