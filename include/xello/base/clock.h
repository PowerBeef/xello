// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>

namespace xello::base {

// Exact Xbox 360 Xenon PowerPC timebase frequency (49.875 MHz).
inline constexpr std::uint64_t guest_tick_frequency_hz = 49'875'000ULL;
inline constexpr std::uint64_t nanoseconds_per_second = 1'000'000'000ULL;
// Windows FILETIME / Xbox 360 KeQuerySystemTime ticks (100 ns intervals since 1601-01-01 UTC).
inline constexpr std::uint64_t filetime_ticks_per_second = 10'000'000ULL;
inline constexpr std::uint64_t unix_to_filetime_epoch_offset = 116'444'736'000'000'000ULL;

// Pure 128-bit scaling helpers (zero overflow, deterministic across all frequencies).
[[nodiscard]] std::uint64_t ScaleHostTicksToGuestTicks(std::uint64_t host_ticks,
                                                       std::uint64_t host_freq,
                                                       double scale = 1.0) noexcept;
[[nodiscard]] std::uint64_t ScaleHostTicksToNs(std::uint64_t host_ticks,
                                               std::uint64_t host_freq) noexcept;
[[nodiscard]] std::uint64_t UnixSecondsToFiletime(std::int64_t unix_seconds,
                                                  std::uint32_t nanoseconds = 0U) noexcept;
[[nodiscard]] std::int64_t FiletimeToUnixSeconds(std::uint64_t filetime) noexcept;

// Ordered ARM64 hardware counter primitives (ISB + MRS CNTVCT_EL0 / CNTFRQ_EL0).
[[nodiscard]] std::uint64_t QueryHostCounter() noexcept;
[[nodiscard]] std::uint64_t QueryHostCounterFrequency() noexcept;

// Standalone / global guest clock implementing C++23 race-free ARM64 seqlock-ordered CNTVCT_EL0
// reads, 128-bit scaling to 49.875 MHz Xenon ticks, Windows FILETIME system time, and
// lock-free monotonic guarantees across pause and time-scale transitions.
class GuestClock {
 public:
  using CounterSource = std::uint64_t (*)() noexcept;

  GuestClock() noexcept;
  GuestClock(CounterSource counter_source, std::uint64_t host_frequency_hz,
             std::uint64_t initial_filetime) noexcept;

  GuestClock(const GuestClock&) = delete;
  GuestClock& operator=(const GuestClock&) = delete;

  [[nodiscard]] static GuestClock& Global() noexcept;

  [[nodiscard]] std::uint64_t QueryGuestTickCount() noexcept;
  [[nodiscard]] static constexpr std::uint64_t QueryGuestTickFrequency() noexcept {
    return guest_tick_frequency_hz;
  }
  [[nodiscard]] std::uint64_t QueryHostUptimeNs() noexcept;
  [[nodiscard]] std::uint64_t QueryGuestSystemTime() noexcept;

  void SetPaused(bool paused) noexcept;
  [[nodiscard]] bool IsPaused() const noexcept;

  void SetScale(double scale) noexcept;
  [[nodiscard]] double GetScale() const noexcept;

  void SetGuestSystemTimeBase(std::uint64_t filetime) noexcept;
  void Reset() noexcept;

 private:
  static constexpr std::size_t cache_line_bytes = 128U;

  struct EpochState {
    std::uint64_t base_host_counter = 0;
    __uint128_t accumulated_scaled_ticks = 0;
    __uint128_t filetime_anchor_scaled_ticks = 0;
    std::uint64_t filetime_anchor = unix_to_filetime_epoch_offset;
    std::uint64_t scale_ppm = 1'000'000ULL;
    double scale = 1.0;
    std::uint64_t system_time_gen = 0;
    bool paused = false;
  };

  // All fields published through the seqlock are lock-free atomics accessed with
  // memory_order_relaxed so concurrent reads/writes are formally race-free under C++23.
  struct AtomicEpochState {
    std::atomic<std::uint64_t> base_host_counter{0};
    std::atomic<std::uint64_t> accumulated_scaled_lo{0};
    std::atomic<std::uint64_t> accumulated_scaled_hi{0};
    std::atomic<std::uint64_t> filetime_anchor_scaled_lo{0};
    std::atomic<std::uint64_t> filetime_anchor_scaled_hi{0};
    std::atomic<std::uint64_t> filetime_anchor{unix_to_filetime_epoch_offset};
    std::atomic<std::uint64_t> scale_ppm{1'000'000ULL};
    std::atomic<std::uint64_t> scale_bits{0};
    std::atomic<std::uint64_t> system_time_gen{0};
    std::atomic<std::uint8_t> paused{0};
  };

  struct Snapshot {
    EpochState epoch;
    std::uint64_t host_counter = 0;
  };

  [[nodiscard]] std::uint64_t ReadCounter() const noexcept;
  [[nodiscard]] Snapshot ReadSnapshot() const noexcept;
  [[nodiscard]] __uint128_t ComputeTotalScaledTicks(const Snapshot& snap) const noexcept;
  void StoreEpochRelaxed(const EpochState& state) noexcept;

  CounterSource counter_source_ = nullptr;
  std::uint64_t host_frequency_hz_ = 0;
  std::atomic<std::uint64_t> start_host_counter_{0};
  std::atomic<std::uint64_t> system_time_gen_{0};

  // Read-mostly seqlock epoch isolated on its own 128 B Apple Silicon cache line.
  alignas(cache_line_bytes) std::atomic<std::uint64_t> seq_{0};
  AtomicEpochState epoch_{};

  // Writer-only state isolated from reader hot lines.
  alignas(cache_line_bytes) mutable std::mutex writer_mutex_;
  EpochState writer_epoch_{};

  // Monotonic guards placed on separate 128 B cache lines to avoid cross-line false sharing.
  alignas(cache_line_bytes) std::atomic<std::uint64_t> last_guest_ticks_{0};
  alignas(cache_line_bytes) std::atomic<std::uint64_t> last_host_uptime_ns_{0};
  alignas(cache_line_bytes) std::atomic<std::uint64_t> last_guest_system_time_{0};
};

// Convenience global clock APIs delegating to GuestClock::Global().
[[nodiscard]] std::uint64_t QueryGuestTickCount() noexcept;
[[nodiscard]] constexpr std::uint64_t QueryGuestTickFrequency() noexcept {
  return guest_tick_frequency_hz;
}
[[nodiscard]] std::uint64_t QueryHostUptimeNs() noexcept;
[[nodiscard]] std::uint64_t QueryGuestSystemTime() noexcept;

void SetGuestClockPaused(bool paused) noexcept;
[[nodiscard]] bool IsGuestClockPaused() noexcept;
void SetGuestClockScale(double scale) noexcept;
[[nodiscard]] double GetGuestClockScale() noexcept;
void SetGuestSystemTimeBase(std::uint64_t filetime) noexcept;

}  // namespace xello::base
