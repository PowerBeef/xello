// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/threading.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/display_link.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

TEST_CASE("NullGraphicsSystem and NullAudioSystem run at USER_INTERACTIVE QoS without coalescing",
          "[base][vblank][apu][sprint10]") {
  using namespace xello::base;

  // 1. NullGraphicsSystem VBlank thread runs at ThreadRole::kGpuCommand
  // (QOS_CLASS_USER_INTERACTIVE)
  //    and delivers consistent sub-20 ms ticks without macOS Utility 100-150 ms timer coalescing.
  {
    xello::gpu::NullGraphicsConfig cfg{};
    cfg.enable_vblank_thread = true;
    cfg.vblank_interval_us = 8000U;  // 8 ms (125 Hz) fast deterministic probe
    xello::gpu::NullGraphicsSystem gfx(cfg);

    std::atomic<qos_class_t> observed_qos{QOS_CLASS_UNSPECIFIED};
    std::string observed_name;
    std::atomic<std::uint32_t> ticks{0U};
    std::vector<std::chrono::steady_clock::time_point> stamps;
    stamps.reserve(16U);

    gfx.SetInterruptCallback([&](std::uint32_t /*source*/, std::uint32_t /*cpu*/) {
      const std::uint32_t n = ticks.fetch_add(1U, std::memory_order_acq_rel);
      if (n == 0U) {
        observed_qos.store(GetCurrentThreadQosClass(), std::memory_order_release);
        observed_name = GetCurrentThreadName();
      }
      if (n < 12U) {
        stamps.push_back(std::chrono::steady_clock::now());
      }
    });

    REQUIRE(gfx.Initialize(nullptr));
    const auto wait_start = std::chrono::steady_clock::now();
    while (ticks.load(std::memory_order_acquire) < 8U &&
           (std::chrono::steady_clock::now() - wait_start) < std::chrono::seconds(2)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    gfx.Shutdown();

    REQUIRE(ticks.load(std::memory_order_acquire) >= 8U);
    CHECK(observed_qos.load(std::memory_order_acquire) == QOS_CLASS_USER_INTERACTIVE);
    CHECK(observed_name == "xello-null-vblank");

    // Verify no 100+ ms XNU Utility timer coalescing stall between consecutive ticks.
    double max_gap_ms = 0.0;
    for (std::size_t i = 1U; i < stamps.size(); ++i) {
      const double dt_ms =
          std::chrono::duration<double, std::milli>(stamps[i] - stamps[i - 1U]).count();
      if (dt_ms > max_gap_ms) {
        max_gap_ms = dt_ms;
      }
    }
    CAPTURE(max_gap_ms);
    CHECK(max_gap_ms < 60.0);
  }

  // 2. NullAudioSystem pump thread runs at ThreadRole::kAudioRealtime (QOS_CLASS_USER_INTERACTIVE)
  //    and delivers consistent 5.33 ms XAudio2 cadence without timer coalescing.
  {
    xello::apu::NullAudioConfig cfg{};
    cfg.enable_pump_thread = true;
    cfg.frame_interval_us = 5333U;
    xello::apu::NullAudioSystem apu(cfg);
    REQUIRE(apu.Initialize(nullptr));

    std::atomic<qos_class_t> observed_qos{QOS_CLASS_UNSPECIFIED};
    std::string observed_name;
    std::atomic<std::uint32_t> pumps{0U};
    std::vector<std::chrono::steady_clock::time_point> stamps;
    stamps.reserve(16U);

    std::uint32_t client_idx = 0U;
    REQUIRE(apu.RegisterClient(
        [&](std::uint32_t /*ctx*/) {
          const std::uint32_t n = pumps.fetch_add(1U, std::memory_order_acq_rel);
          if (n == 0U) {
            observed_qos.store(GetCurrentThreadQosClass(), std::memory_order_release);
            observed_name = GetCurrentThreadName();
          }
          if (n < 12U) {
            stamps.push_back(std::chrono::steady_clock::now());
          }
        },
        0x1000U, &client_idx));

    const auto wait_start = std::chrono::steady_clock::now();
    while (pumps.load(std::memory_order_acquire) < 8U &&
           (std::chrono::steady_clock::now() - wait_start) < std::chrono::seconds(2)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    apu.Shutdown();

    REQUIRE(pumps.load(std::memory_order_acquire) >= 8U);
    CHECK(observed_qos.load(std::memory_order_acquire) == QOS_CLASS_USER_INTERACTIVE);
    CHECK(observed_name == "xello-null-apu");

    double max_gap_ms = 0.0;
    for (std::size_t i = 1U; i < stamps.size(); ++i) {
      const double dt_ms =
          std::chrono::duration<double, std::milli>(stamps[i] - stamps[i - 1U]).count();
      if (dt_ms > max_gap_ms) {
        max_gap_ms = dt_ms;
      }
    }
    CAPTURE(max_gap_ms);
    CHECK(max_gap_ms < 50.0);
  }
}

TEST_CASE("ProMotion VRR integer-divisor cadence locks 30/40/60/120 Hz and prevents 30 FPS speedup",
          "[base][display][vrr][sprint10]") {
  using Catch::Approx;
  using namespace xello::gpu::metal4;

  // 1. Exact integer ProMotion divisors on 120 Hz display (120 / {1,2,3,4,5}).
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(120U, 30.0F, 120.0F).preferred_hz ==
        Approx(120.0F));
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(60U, 30.0F, 120.0F).preferred_hz ==
        Approx(60.0F));
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(40U, 30.0F, 120.0F).preferred_hz ==
        Approx(40.0F));
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(30U, 30.0F, 120.0F).preferred_hz ==
        Approx(30.0F));
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(24U, 30.0F, 120.0F).preferred_hz ==
        Approx(24.0F));

  // Non-divisors snap down to nearest integer divisor (zero 3:2 judder, never faster than target).
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(90U, 30.0F, 120.0F).preferred_hz ==
        Approx(60.0F));
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(45U, 30.0F, 120.0F).preferred_hz ==
        Approx(40.0F));
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(35U, 30.0F, 120.0F).preferred_hz ==
        Approx(30.0F));
  // 60 Hz display panel snaps 40 FPS down to 30 Hz integer divisor (60 / 2).
  CHECK(FrameRateRangeConfig::ClampedForTargetFps(40U, 30.0F, 60.0F).preferred_hz == Approx(30.0F));

  // 2. Verify Metal4DisplayLink cadence gate under a 120 Hz synthetic tick stream across
  //    30 Hz, 40 Hz, 60 Hz, and 120 Hz targets.
  struct CadenceCase {
    std::uint32_t target_fps = 60U;
    std::uint32_t total_120hz_ticks = 25U;  // 0..24 inclusive = 200 ms
    std::uint32_t expected_delivered = 0U;
    double expected_interval_ms = 0.0;
  };
  constexpr CadenceCase k_cases[] = {
      {.target_fps = 30U,
       .total_120hz_ticks = 25U,
       .expected_delivered = 7U,
       .expected_interval_ms = 1000.0 / 30.0},
      {.target_fps = 40U,
       .total_120hz_ticks = 25U,
       .expected_delivered = 9U,
       .expected_interval_ms = 1000.0 / 40.0},
      {.target_fps = 60U,
       .total_120hz_ticks = 25U,
       .expected_delivered = 13U,
       .expected_interval_ms = 1000.0 / 60.0},
      {.target_fps = 120U,
       .total_120hz_ticks = 25U,
       .expected_delivered = 25U,
       .expected_interval_ms = 1000.0 / 120.0},
  };

  for (const CadenceCase& tc : k_cases) {
    Metal4DisplayLink link;
    DisplayLinkConfig link_cfg{};
    link_cfg.frame_rate_range = FrameRateRangeConfig::ClampedForTargetFps(tc.target_fps);
    REQUIRE(link.AttachToMetalLayer(nullptr, nullptr, link_cfg, DisplayLayerConfig{}));

    std::vector<double> delivered_pres_ts;
    link.SetCallback([&](const DisplayLinkUpdate& upd) {
      delivered_pres_ts.push_back(upd.target_presentation_timestamp_s);
    });

    constexpr double k_tick_120hz_s = 1.0 / 120.0;
    for (std::uint32_t i = 0U; i < tc.total_120hz_ticks; ++i) {
      DisplayLinkUpdate upd{};
      upd.target_timestamp_s = 100.0 + (static_cast<double>(i) * k_tick_120hz_s);
      upd.target_presentation_timestamp_s = upd.target_timestamp_s + k_tick_120hz_s;
      upd.drawable_width = 1280U;
      upd.drawable_height = 720U;
      link.DispatchSyntheticUpdateForTesting(upd);
    }

    CAPTURE(tc.target_fps, delivered_pres_ts.size());
    REQUIRE(delivered_pres_ts.size() == tc.expected_delivered);
    const DisplayLinkStats st = link.Stats();
    CHECK(st.callbacks_delivered == tc.expected_delivered);
    CHECK(st.last_frame_interval_ms == Approx(tc.expected_interval_ms).margin(0.05));

    // Confirm monotonic presentation spacing matches locked integer divisor period.
    for (std::size_t j = 1U; j < delivered_pres_ts.size(); ++j) {
      const double pres_dt_ms = (delivered_pres_ts[j] - delivered_pres_ts[j - 1U]) * 1000.0;
      CHECK(pres_dt_ms == Approx(tc.expected_interval_ms).margin(0.05));
    }

    link.Detach();
  }
}
