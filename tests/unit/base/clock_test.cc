// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {

std::atomic<std::uint64_t> fake_host_counter{0};

std::uint64_t ReadFakeHostCounter() noexcept {
  return fake_host_counter.load(std::memory_order_acquire);
}

}  // namespace

TEST_CASE("ARM64 CNTVCT_EL0 counter and 128-bit Xenon 49.875 MHz scaling math are exact",
          "[base][clock]") {
  using namespace xello::base;

  CHECK(QueryGuestTickFrequency() == 49'875'000ULL);
  CHECK(GuestClock::QueryGuestTickFrequency() == 49'875'000ULL);
  const std::uint64_t host_freq = QueryHostCounterFrequency();
  REQUIRE(host_freq > 0ULL);

  // Ordered CNTVCT_EL0 reads are strictly monotonic and advance.
  const std::uint64_t c0 = QueryHostCounter();
  std::uint64_t prev = c0;
  for (int i = 0; i < 1000; ++i) {
    const std::uint64_t cur = QueryHostCounter();
    REQUIRE(cur >= prev);
    prev = cur;
  }

  // Exact 128-bit scaling at Apple Silicon's 24 MHz reference clock + edge/clamping cases.
  constexpr std::uint64_t apple_freq = 24'000'000ULL;
  CHECK(ScaleHostTicksToGuestTicks(0ULL, apple_freq, 1.0) == 0ULL);
  CHECK(ScaleHostTicksToGuestTicks(1000ULL, 0ULL, 1.0) == 0ULL);
  CHECK(ScaleHostTicksToNs(0ULL, apple_freq) == 0ULL);
  CHECK(ScaleHostTicksToNs(1000ULL, 0ULL) == 0ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq, 1.0) == 49'875'000ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq, 2.0) == 99'750'000ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq, 0.5) == 24'937'500ULL);
  // Non-positive / non-finite scales fall back to 1.0; extreme scales clamp to [0.001, 1000.0].
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq, 0.0) == 49'875'000ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq, -5.0) == 49'875'000ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq,
                                   std::numeric_limits<double>::quiet_NaN()) == 49'875'000ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq,
                                   std::numeric_limits<double>::infinity()) == 49'875'000ULL);
  CHECK(ScaleHostTicksToGuestTicks(apple_freq, apple_freq, 0.00001) == 49'875ULL);
  CHECK(ScaleHostTicksToNs(apple_freq, apple_freq) == 1'000'000'000ULL);

  // 10-year tick count must not overflow 64-bit intermediate products.
  constexpr std::uint64_t ten_years_seconds = 10ULL * 365ULL * 86400ULL;
  constexpr std::uint64_t ten_years_host = ten_years_seconds * apple_freq;
  CHECK(ScaleHostTicksToGuestTicks(ten_years_host, apple_freq, 1.0) ==
        ten_years_seconds * 49'875'000ULL);
  CHECK(ScaleHostTicksToNs(ten_years_host, apple_freq) == ten_years_seconds * 1'000'000'000ULL);

  // Windows FILETIME <-> Unix epoch conversion (positive, negative, and pre-1601 clamping).
  CHECK(UnixSecondsToFiletime(0, 0U) == unix_to_filetime_epoch_offset);
  CHECK(FiletimeToUnixSeconds(unix_to_filetime_epoch_offset) == 0);
  constexpr std::int64_t sample_unix = 1'767'225'600LL;  // 2026-01-01T00:00:00Z
  const std::uint64_t ft = UnixSecondsToFiletime(sample_unix, 500'000'000U);
  CHECK(ft == unix_to_filetime_epoch_offset +
                  static_cast<std::uint64_t>(sample_unix) * 10'000'000ULL + 5'000'000ULL);
  CHECK(FiletimeToUnixSeconds(ft) == sample_unix);

  const std::uint64_t neg_ft = UnixSecondsToFiletime(-86400LL, 0U);
  CHECK(neg_ft == unix_to_filetime_epoch_offset - 86400ULL * 10'000'000ULL);
  CHECK(FiletimeToUnixSeconds(neg_ft) == -86400LL);
  CHECK(UnixSecondsToFiletime(-20'000'000'000LL, 300U) == 3ULL);
  CHECK(FiletimeToUnixSeconds(unix_to_filetime_epoch_offset - 1ULL) == -1LL);
}

TEST_CASE("GuestClock handles pause, time scaling, sub-tick stability, and FILETIME anchor",
          "[base][clock]") {
  using namespace xello::base;

  constexpr std::uint64_t synthetic_freq = 24'000'000ULL;
  constexpr std::uint64_t initial_ft = unix_to_filetime_epoch_offset + 1'000'000'000ULL;
  fake_host_counter.store(1'000'000ULL, std::memory_order_release);

  GuestClock clock(&ReadFakeHostCounter, synthetic_freq, initial_ft);
  CHECK(clock.QueryGuestTickCount() == 0ULL);
  CHECK(clock.QueryHostUptimeNs() == 0ULL);
  CHECK(clock.QueryGuestSystemTime() == initial_ft);
  CHECK_FALSE(clock.IsPaused());
  CHECK(clock.GetScale() == Catch::Approx(1.0));

  // Advance 1.0 host second -> exact 49,875,000 guest ticks & +10,000,000 FILETIME ticks.
  fake_host_counter.fetch_add(synthetic_freq, std::memory_order_acq_rel);
  CHECK(clock.QueryGuestTickCount() == 49'875'000ULL);
  CHECK(clock.QueryHostUptimeNs() == 1'000'000'000ULL);
  CHECK(clock.QueryGuestSystemTime() == initial_ft + 10'000'000ULL);

  // Pause: host uptime advances, guest ticks and guest FILETIME remain frozen.
  clock.SetPaused(true);
  CHECK(clock.IsPaused());
  fake_host_counter.fetch_add(10ULL * synthetic_freq, std::memory_order_acq_rel);
  CHECK(clock.QueryGuestTickCount() == 49'875'000ULL);
  CHECK(clock.QueryGuestSystemTime() == initial_ft + 10'000'000ULL);
  CHECK(clock.QueryHostUptimeNs() == 11'000'000'000ULL);

  // Unpause: advances smoothly from frozen position with zero jump.
  clock.SetPaused(false);
  CHECK_FALSE(clock.IsPaused());
  fake_host_counter.fetch_add(synthetic_freq, std::memory_order_acq_rel);
  CHECK(clock.QueryGuestTickCount() == 2ULL * 49'875'000ULL);
  CHECK(clock.QueryGuestSystemTime() == initial_ft + 20'000'000ULL);

  // Scale to 2.0x: 1 host second yields 2 guest seconds.
  clock.SetScale(2.0);
  CHECK(clock.GetScale() == Catch::Approx(2.0));
  fake_host_counter.fetch_add(synthetic_freq, std::memory_order_acq_rel);
  CHECK(clock.QueryGuestTickCount() == 4ULL * 49'875'000ULL);
  CHECK(clock.QueryGuestSystemTime() == initial_ft + 40'000'000ULL);

  // Rapid sub-tick pause/resume transitions accumulate zero drift.
  clock.SetScale(1.0);
  const std::uint64_t before_ticks = clock.QueryGuestTickCount();
  for (int i = 0; i < 1000; ++i) {
    fake_host_counter.fetch_add(24ULL, std::memory_order_acq_rel);  // 1 us each
    clock.SetPaused(true);
    fake_host_counter.fetch_add(100ULL, std::memory_order_acq_rel);  // ignored while paused
    clock.SetPaused(false);
  }
  // 1000 x 1 us = 1 ms = exactly 49,875 guest ticks.
  CHECK(clock.QueryGuestTickCount() == before_ticks + 49'875ULL);

  // SetGuestSystemTimeBase re-anchors FILETIME without perturbing guest tick counter,
  // including when called after unpaused counter progression.
  fake_host_counter.fetch_add(synthetic_freq / 2U, std::memory_order_acq_rel);
  const std::uint64_t custom_ft = unix_to_filetime_epoch_offset + 50'000'000'000ULL;
  const std::uint64_t ticks_snapshot = clock.QueryGuestTickCount();
  clock.SetGuestSystemTimeBase(custom_ft);
  CHECK(clock.QueryGuestSystemTime() == custom_ft);
  CHECK(clock.QueryGuestTickCount() == ticks_snapshot);
  fake_host_counter.fetch_add(synthetic_freq, std::memory_order_acq_rel);
  CHECK(clock.QueryGuestSystemTime() == custom_ft + 10'000'000ULL);
  CHECK(clock.QueryGuestTickCount() == ticks_snapshot + 49'875'000ULL);

  // Idempotent no-op calls for SetPaused / SetScale + Reset() restoring clean baseline.
  clock.SetPaused(false);
  clock.SetScale(1.0);
  clock.SetScale(-10.0);  // Clamps back to 1.0
  CHECK(clock.GetScale() == Catch::Approx(1.0));
  clock.SetPaused(true);
  clock.SetScale(3.0);
  CHECK(clock.IsPaused());
  CHECK(clock.GetScale() == Catch::Approx(3.0));
  clock.Reset();
  CHECK_FALSE(clock.IsPaused());
  CHECK(clock.GetScale() == Catch::Approx(1.0));
  CHECK(clock.QueryGuestTickCount() == 0ULL);
  CHECK(clock.QueryHostUptimeNs() == 0ULL);
  fake_host_counter.fetch_add(synthetic_freq, std::memory_order_acq_rel);
  CHECK(clock.QueryGuestTickCount() == 49'875'000ULL);
  CHECK(clock.QueryHostUptimeNs() == 1'000'000'000ULL);
}

TEST_CASE("Live GuestClock stays strictly monotonic under 6-thread concurrent pause/scale stress",
          "[base][clock]") {
  using namespace xello::base;

  GuestClock clock;
  const std::uint64_t t0 = clock.QueryGuestTickCount();
  const std::uint64_t ns0 = clock.QueryHostUptimeNs();
  const std::uint64_t ft0 = clock.QueryGuestSystemTime();
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  const std::uint64_t t1 = clock.QueryGuestTickCount();
  const std::uint64_t ns1 = clock.QueryHostUptimeNs();
  const std::uint64_t ft1 = clock.QueryGuestSystemTime();

  CHECK(t1 > t0);
  CHECK(ns1 > ns0);
  CHECK(ft1 >= ft0);

  // Verify real-clock ratio matches 49.875 MHz closely.
  const double elapsed_sec = static_cast<double>(ns1 - ns0) / 1e9;
  const double expected_ticks = elapsed_sec * static_cast<double>(guest_tick_frequency_hz);
  CHECK(static_cast<double>(t1 - t0) == Catch::Approx(expected_ticks).epsilon(0.05));

  // Concurrent readers + mutator exercising ARM64 seqlock ordering.
  std::atomic<bool> done{false};
  std::atomic<std::uint64_t> monotonicity_violations{0};

  std::vector<std::thread> readers;
  readers.reserve(6U);
  for (int tid = 0; tid < 6; ++tid) {
    readers.emplace_back([&]() {
      std::uint64_t prev_ticks = clock.QueryGuestTickCount();
      std::uint64_t prev_ns = clock.QueryHostUptimeNs();
      while (!done.load(std::memory_order_acquire)) {
        const std::uint64_t ticks = clock.QueryGuestTickCount();
        const std::uint64_t ns = clock.QueryHostUptimeNs();
        if (ticks < prev_ticks || ns < prev_ns) {
          monotonicity_violations.fetch_add(1U, std::memory_order_relaxed);
        }
        prev_ticks = ticks;
        prev_ns = ns;
      }
    });
  }

  for (int i = 0; i < 200; ++i) {
    clock.SetScale((i % 2 == 0) ? 1.5 : 0.75);
    clock.SetPaused((i % 5) == 0);
    std::this_thread::yield();
  }
  clock.SetPaused(false);
  clock.SetScale(1.0);
  done.store(true, std::memory_order_release);

  for (auto& reader : readers) {
    reader.join();
  }

  CHECK(monotonicity_violations.load() == 0ULL);

  // Global free-function wrappers (pause, scale, FILETIME base, restore clean defaults).
  CHECK(QueryGuestTickCount() >= 0ULL);
  CHECK(QueryHostUptimeNs() >= 0ULL);
  CHECK(QueryGuestSystemTime() > unix_to_filetime_epoch_offset);

  SetGuestClockPaused(true);
  CHECK(IsGuestClockPaused());
  const std::uint64_t frozen_global = QueryGuestTickCount();
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  CHECK(QueryGuestTickCount() == frozen_global);
  SetGuestClockPaused(false);
  CHECK_FALSE(IsGuestClockPaused());

  SetGuestClockScale(2.0);
  CHECK(GetGuestClockScale() == Catch::Approx(2.0));
  SetGuestClockScale(1.0);
  CHECK(GetGuestClockScale() == Catch::Approx(1.0));

  const std::uint64_t saved_global_ft = QueryGuestSystemTime();
  SetGuestSystemTimeBase(saved_global_ft + 10'000'000ULL);
  CHECK(QueryGuestSystemTime() >= saved_global_ft + 10'000'000ULL);
}

TEST_CASE("CPU-OPT-9: GuestClock FastInlineState tracks pause/scale and exact 133/64 identity",
          "[base][clock][sprint5]") {
  using namespace xello::base;

  // Synthetic counter source disables fast_inline_ok (since JIT reads hardware CNTVCT_EL0).
  GuestClock synthetic_clock(&ReadFakeHostCounter, apple_silicon_cntfrq_hz,
                             unix_to_filetime_epoch_offset);
  CHECK(synthetic_clock.fast_inline_state()->fast_inline_ok.load() == 0U);

  // Live Apple Silicon 24 MHz clock enables fast_inline_ok in default unpaused 1.0x state.
  GuestClock live_clock;
  const auto* fast = live_clock.fast_inline_state();
  REQUIRE(fast != nullptr);
  if (QueryHostCounterFrequency() == apple_silicon_cntfrq_hz) {
    CHECK(fast->fast_inline_ok.load() == 1U);
    CHECK((fast->seq.load() & 1ULL) == 0ULL);

    live_clock.SetPaused(true);
    CHECK(fast->fast_inline_ok.load() == 0U);
    live_clock.SetPaused(false);
    CHECK(fast->fast_inline_ok.load() == 1U);

    live_clock.SetScale(1.5);
    CHECK(fast->fast_inline_ok.load() == 0U);
    live_clock.SetScale(1.0);
    CHECK(fast->fast_inline_ok.load() == 1U);

    live_clock.Reset();
    CHECK(fast->fast_inline_ok.load() == 1U);
  }

  // Verify exact (delta * 133) >> 6 == ScaleHostTicksToGuestTicks(delta, 24'000'000, 1.0)
  // across boundary and multi-year deltas with zero drift.
  for (const std::uint64_t delta :
       {0ULL, 1ULL, 31ULL, 63ULL, 64ULL, 65ULL, 24'000'000ULL, (1ULL << 48U) + 12345ULL}) {
    const __uint128_t prod =
        static_cast<__uint128_t>(delta) * static_cast<__uint128_t>(guest_tick_ratio_num);
    const auto fast_ticks = static_cast<std::uint64_t>(prod >> guest_tick_ratio_shift);
    CHECK(fast_ticks == ScaleHostTicksToGuestTicks(delta, apple_silicon_cntfrq_hz, 1.0));
  }
}
