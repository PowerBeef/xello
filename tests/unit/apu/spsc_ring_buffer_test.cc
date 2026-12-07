// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/spsc_ring_buffer.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <thread>

namespace {

using xello::apu::AudioFrame;
using xello::apu::SpscAudioRingBuffer;

AudioFrame MakeConstantFrame(float value) {
  AudioFrame frame{};
  frame.samples.fill(value);
  return frame;
}

}  // namespace

TEST_CASE("SpscAudioRingBuffer enforces capacity cap, overruns, underruns, and smooth fade-out",
          "[apu][spsc]") {
  SpscAudioRingBuffer ring(4U);

  CHECK(ring.max_queued_frames() == 4U);
  CHECK(ring.Empty());
  CHECK(ring.QueuedFrames() == 0U);
  CHECK(ring.underruns() == 0U);
  CHECK(ring.overruns() == 0U);

  // Fill to default cap (4 frames = 21.33 ms max).
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    REQUIRE(ring.TryPush(MakeConstantFrame(0.25F * static_cast<float>(i + 1U))));
  }
  CHECK(ring.QueuedFrames() == 4U);
  CHECK(ring.pushed_frames() == 4U);

  // 5th push triggers clean overrun drop without corrupting queued frames.
  CHECK_FALSE(ring.TryPush(MakeConstantFrame(0.99F)));
  CHECK(ring.overruns() == 1U);
  CHECK(ring.QueuedFrames() == 4U);

  // Pop all 4 frames in strict FIFO order.
  AudioFrame out{};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    REQUIRE(ring.TryPop(&out));
    const float expected = 0.25F * static_cast<float>(i + 1U);
    CHECK(out.ChannelData(0U)[0U] == Catch::Approx(expected));
    CHECK(out.ChannelData(5U)[255U] == Catch::Approx(expected));
  }
  CHECK(ring.Empty());
  CHECK(ring.popped_frames() == 4U);

  // Next PopOrFadeOut hits underrun and ramps smoothly from last sample (1.0F) down to 0.0F!
  CHECK_FALSE(ring.PopOrFadeOut(&out));
  CHECK(ring.underruns() == 1U);

  const float* ch0 = out.ChannelData(0U);
  CHECK(ch0[0U] < 1.0F);
  CHECK(ch0[0U] > 0.9F);
  for (std::uint32_t i = 1U; i < xello::apu::underrun_fade_samples; ++i) {
    CHECK(ch0[i] <= ch0[i - 1U]);
  }
  CHECK(ch0[xello::apu::underrun_fade_samples - 1U] == Catch::Approx(0.0F).margin(1e-6F));
  CHECK(ch0[xello::apu::underrun_fade_samples] == 0.0F);
  CHECK(ch0[255U] == 0.0F);

  // Second consecutive underrun outputs pure silence (no repeated fade-out click).
  CHECK_FALSE(ring.PopOrFadeOut(&out));
  CHECK(ring.underruns() == 2U);
  for (const float s : out.samples) {
    CHECK(s == 0.0F);
  }

  // Null pointer checks.
  CHECK_FALSE(ring.TryPop(nullptr));
  CHECK_FALSE(ring.PopOrFadeOut(nullptr));
}

TEST_CASE("SpscAudioRingBuffer handles uint32_t index wrap-around and dynamic capacity clamp",
          "[apu][spsc]") {
  SpscAudioRingBuffer ring(4U);

  ring.SetMaxQueuedFrames(0U);
  CHECK(ring.max_queued_frames() == 1U);
  ring.SetMaxQueuedFrames(999U);
  CHECK(ring.max_queued_frames() == SpscAudioRingBuffer::PhysicalCapacity());
  ring.SetMaxQueuedFrames(4U);

  // Position indices right across UINT32_MAX -> 0 wrap boundary.
  ring.SetIndicesForTesting(0xFFFFFFFEU, 0xFFFFFFFEU);
  CHECK(ring.Empty());

  for (std::uint32_t i = 0U; i < 4U; ++i) {
    AudioFrame* slot = ring.BeginWrite();
    REQUIRE(slot != nullptr);
    slot->samples.fill(static_cast<float>(i + 10U));
    ring.CommitWrite();
  }
  CHECK(ring.QueuedFrames() == 4U);
  CHECK(ring.BeginWrite() == nullptr);

  AudioFrame out{};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    REQUIRE(ring.TryPop(&out));
    CHECK(out.samples[0U] == Catch::Approx(static_cast<float>(i + 10U)));
  }
  CHECK(ring.Empty());

  ring.Reset(true);
  CHECK(ring.underruns() == 0U);
  CHECK(ring.overruns() == 0U);

  // Verify default capacity (12 frames = 64 ms cap) and monotonic scaled cushion/pre-roll helpers.
  SpscAudioRingBuffer default_ring;
  CHECK(default_ring.max_queued_frames() == xello::apu::default_max_queued_frames);
  CHECK(xello::apu::default_max_queued_frames == 12U);
  CHECK(xello::apu::ComputeTargetQueuedFrames(12U) == 6U);
  CHECK(xello::apu::ComputeStartupPrerollFrames(12U) == 4U);
  CHECK(xello::apu::ComputeTargetQueuedFrames(8U) == 4U);
  CHECK(xello::apu::ComputeStartupPrerollFrames(8U) == 3U);
  CHECK(xello::apu::ComputeTargetQueuedFrames(4U) == 2U);
  CHECK(xello::apu::ComputeStartupPrerollFrames(4U) == 2U);
  CHECK(xello::apu::ComputeTargetQueuedFrames(2U) == 1U);
  CHECK(xello::apu::ComputeStartupPrerollFrames(2U) == 1U);
  CHECK(xello::apu::ComputeTargetQueuedFrames(1U) == 1U);
  CHECK(xello::apu::ComputeStartupPrerollFrames(1U) == 1U);
  CHECK(xello::apu::ComputeTargetQueuedFrames(32U) == 6U);
  CHECK(xello::apu::ComputeStartupPrerollFrames(32U) == 4U);
  for (std::uint32_t cap = 1U; cap <= xello::apu::spsc_ring_max_capacity; ++cap) {
    const std::uint32_t target = xello::apu::ComputeTargetQueuedFrames(cap);
    const std::uint32_t preroll = xello::apu::ComputeStartupPrerollFrames(cap);
    CHECK(preroll >= 1U);
    CHECK(preroll <= target);
    CHECK(target <= cap);
  }
}

TEST_CASE("SpscAudioRingBuffer multi-threaded lock-free SPSC integrity under contention",
          "[apu][spsc]") {
  SpscAudioRingBuffer ring(8U);
  constexpr std::uint32_t total_frames = 2000U;

  std::atomic<bool> start{false};
  std::atomic<std::uint32_t> mismatches{0U};

  std::thread producer([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    AudioFrame frame{};
    for (std::uint32_t seq = 0U; seq < total_frames; ++seq) {
      const auto val = static_cast<float>(seq);
      frame.ChannelData(0U)[0U] = val;
      frame.ChannelData(5U)[255U] = val + 0.5F;
      while (!ring.TryPush(frame)) {
        std::this_thread::yield();
      }
    }
  });

  std::thread consumer([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    AudioFrame frame{};
    for (std::uint32_t expected = 0U; expected < total_frames; ++expected) {
      while (!ring.TryPop(&frame)) {
        std::this_thread::yield();
      }
      const auto expected_val = static_cast<float>(expected);
      if (frame.ChannelData(0U)[0U] != expected_val ||
          frame.ChannelData(5U)[255U] != (expected_val + 0.5F)) {
        mismatches.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  start.store(true, std::memory_order_release);
  producer.join();
  consumer.join();

  CHECK(mismatches.load() == 0U);
  CHECK(ring.Empty());
  CHECK(ring.pushed_frames() == total_frames);
  CHECK(ring.popped_frames() == total_frames);
}
