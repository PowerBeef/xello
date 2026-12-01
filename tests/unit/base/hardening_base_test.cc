// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

std::atomic<std::uint64_t> synthetic_counter{1'000'000ULL};

std::uint64_t ReadSyntheticCounter() noexcept {
  return synthetic_counter.load(std::memory_order_acquire);
}

}  // namespace

TEST_CASE("GuestClock QueryGuestSystemTime stays strictly monotonic across pause/scale stress",
          "[base][clock][hardening][h6]") {
  using namespace xello::base;

  GuestClock clock;
  std::atomic<bool> done{false};
  std::atomic<std::uint64_t> host_violations{0U};
  std::atomic<std::uint64_t> tick_violations{0U};
  std::atomic<std::uint64_t> uptime_violations{0U};
  std::atomic<std::uint64_t> systime_violations{0U};

  std::vector<std::thread> readers;
  readers.reserve(6U);
  for (int tid = 0; tid < 6; ++tid) {
    readers.emplace_back([&]() {
      std::uint64_t prev_host = QueryHostCounter();
      std::uint64_t prev_ticks = clock.QueryGuestTickCount();
      std::uint64_t prev_uptime = clock.QueryHostUptimeNs();
      std::uint64_t prev_systime = clock.QueryGuestSystemTime();
      while (!done.load(std::memory_order_acquire)) {
        const std::uint64_t host = QueryHostCounter();
        const std::uint64_t ticks = clock.QueryGuestTickCount();
        const std::uint64_t uptime = clock.QueryHostUptimeNs();
        const std::uint64_t systime = clock.QueryGuestSystemTime();
        if (host < prev_host) {
          host_violations.fetch_add(1U, std::memory_order_relaxed);
        }
        if (ticks < prev_ticks) {
          tick_violations.fetch_add(1U, std::memory_order_relaxed);
        }
        if (uptime < prev_uptime) {
          uptime_violations.fetch_add(1U, std::memory_order_relaxed);
        }
        if (systime < prev_systime) {
          systime_violations.fetch_add(1U, std::memory_order_relaxed);
        }
        prev_host = host;
        prev_ticks = ticks;
        prev_uptime = uptime;
        prev_systime = systime;
      }
    });
  }

  for (int i = 0; i < 600; ++i) {
    clock.SetPaused((i % 3) == 0);
    clock.SetScale((i % 4 == 0) ? 2.5 : ((i % 4 == 1) ? 0.25 : 1.0));
    std::this_thread::yield();
  }
  clock.SetPaused(false);
  clock.SetScale(1.0);
  done.store(true, std::memory_order_release);

  for (auto& reader : readers) {
    reader.join();
  }

  CHECK(host_violations.load() == 0U);
  CHECK(tick_violations.load() == 0U);
  CHECK(uptime_violations.load() == 0U);
  CHECK(systime_violations.load() == 0U);
}

TEST_CASE("GuestClock system time monotonic floor handles pause/scale and explicit re-anchor",
          "[base][clock][hardening][h6]") {
  using namespace xello::base;

  constexpr std::uint64_t freq = 24'000'000ULL;
  constexpr std::uint64_t base_ft = unix_to_filetime_epoch_offset + 10'000'000'000ULL;
  synthetic_counter.store(1'000'000ULL, std::memory_order_release);

  GuestClock clock(&ReadSyntheticCounter, freq, base_ft);
  const std::uint64_t t0 = clock.QueryGuestSystemTime();
  CHECK(t0 == base_ft);

  // Advance 2 seconds, read system time, then intentionally regress synthetic counter to verify
  // the monotonic floor protects QueryGuestSystemTime() across pause/scale transitions.
  synthetic_counter.fetch_add(2ULL * freq, std::memory_order_acq_rel);
  const std::uint64_t t1 = clock.QueryGuestSystemTime();
  CHECK(t1 == base_ft + 20'000'000ULL);

  synthetic_counter.fetch_sub(freq, std::memory_order_acq_rel);
  clock.SetPaused(true);
  CHECK(clock.QueryGuestSystemTime() >= t1);
  clock.SetPaused(false);
  clock.SetScale(0.5);
  CHECK(clock.QueryGuestSystemTime() >= t1);

  // Explicit SetGuestSystemTimeBase() is allowed to re-anchor wall clock to an earlier FILETIME.
  constexpr std::uint64_t earlier_ft = unix_to_filetime_epoch_offset + 5'000'000'000ULL;
  clock.SetGuestSystemTimeBase(earlier_ft);
  CHECK(clock.QueryGuestSystemTime() == earlier_ft);

  synthetic_counter.fetch_add(freq, std::memory_order_acq_rel);
  // At 0.5x scale, 1 host second advances FILETIME by 0.5 seconds (5,000,000 ticks).
  CHECK(clock.QueryGuestSystemTime() == earlier_ft + 5'000'000ULL);
}
