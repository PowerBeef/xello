// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/apu/audio_system.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace xello::apu {

inline constexpr std::size_t audio_cache_line_bytes = 128U;
inline constexpr std::uint32_t spsc_ring_max_capacity = 32U;  // Must be power of two.
inline constexpr std::uint32_t spsc_ring_slot_mask = spsc_ring_max_capacity - 1U;
inline constexpr std::uint32_t default_max_queued_frames = 12U;  // 12 * 5.333 ms = 64.0 ms cap.
inline constexpr std::uint32_t default_target_queued_frames =
    6U;  // 6 * 5.333 ms = 32.0 ms cushion.
inline constexpr std::uint32_t default_startup_preroll_frames =
    4U;  // 4 * 5.333 ms = 21.33 ms pre-roll.
inline constexpr std::uint32_t auto_startup_preroll_frames = 0xFFFFFFFFU;
inline constexpr std::uint32_t underrun_fade_samples = 64U;  // 1.33 ms linear fade-out.

// Computes the steady-state SPSC target queue depth (in 256-sample frames) scaled cleanly from
// `max_queued_frames`: 6 frames (32.0 ms) at the default cap of 12 (absorbing 30-34.7 ms zone-load
// DPC stalls cleanly while staying under the 45 ms ITU-R A/V sync threshold), scaling down to
// 2 frames (10.67 ms) when callers explicitly configure low-latency `max_queued_frames = 4`.
[[nodiscard]] constexpr std::uint32_t ComputeTargetQueuedFrames(
    std::uint32_t max_queued_frames) noexcept {
  const std::uint32_t cap = std::clamp(max_queued_frames, 1U, spsc_ring_max_capacity);
  return std::min(cap, std::clamp(cap / 2U, 1U, default_target_queued_frames));
}

// Computes the startup/post-idle pre-roll threshold (in 256-sample frames) scaled cleanly from
// `max_queued_frames`: 4 frames (21.33 ms) at default cap 12, 3 at cap 8, 2 at cap 4, always
// bounded by ComputeTargetQueuedFrames(cap) so small rings never deadlock.
[[nodiscard]] constexpr std::uint32_t ComputeStartupPrerollFrames(
    std::uint32_t max_queued_frames) noexcept {
  const std::uint32_t cap = std::clamp(max_queued_frames, 1U, spsc_ring_max_capacity);
  const std::uint32_t target = ComputeTargetQueuedFrames(cap);
  return std::min(target, std::clamp((cap + 1U) / 3U, 2U, default_startup_preroll_frames));
}

static_assert((spsc_ring_max_capacity & (spsc_ring_max_capacity - 1U)) == 0U,
              "spsc_ring_max_capacity must be a power of two.");

// Planar 6-channel (FL, FR, C, LFE, BL, BR) x 256-sample host-endian float32 audio frame.
// Planar layout gives stride-1 contiguous per-channel vectors for Accelerate vDSP.
struct alignas(16) AudioFrame {
  std::array<float, xaudio_frame_floats> samples{};

  [[nodiscard]] float* ChannelData(std::uint32_t channel) noexcept {
    return samples.data() + (static_cast<std::size_t>(channel) * xaudio_frame_samples);
  }

  [[nodiscard]] const float* ChannelData(std::uint32_t channel) const noexcept {
    return samples.data() + (static_cast<std::size_t>(channel) * xaudio_frame_samples);
  }

  void Clear() noexcept { samples.fill(0.0F); }
};

static_assert(sizeof(AudioFrame) == xaudio_frame_bytes);

// Lock-free single-producer / single-consumer audio frame ring buffer.
//
// Invariants:
//  - Producer (XAudio2 guest submit / mixer) is the sole writer of write_index_.
//  - Consumer (CoreAudio AUHAL RT callback) is the sole writer of read_index_.
//  - Separate 128-byte Apple Silicon cache lines eliminate producer/consumer false sharing.
//  - Strict acquire/release memory ordering; zero heap allocations; zero mutexes.
//  - Smooth linear fade-out on underrun prevents audible clicks/pops.
class SpscAudioRingBuffer {
 public:
  explicit SpscAudioRingBuffer(std::uint32_t max_queued_frames = default_max_queued_frames) noexcept
      : max_queued_frames_(ClampCapacity(max_queued_frames)) {}

  SpscAudioRingBuffer(const SpscAudioRingBuffer&) = delete;
  SpscAudioRingBuffer& operator=(const SpscAudioRingBuffer&) = delete;
  SpscAudioRingBuffer(SpscAudioRingBuffer&&) = delete;
  SpscAudioRingBuffer& operator=(SpscAudioRingBuffer&&) = delete;

  [[nodiscard]] static constexpr std::uint32_t ClampCapacity(std::uint32_t frames) noexcept {
    return std::clamp(frames, 1U, spsc_ring_max_capacity);
  }

  void SetMaxQueuedFrames(std::uint32_t max_queued_frames) noexcept {
    max_queued_frames_.store(ClampCapacity(max_queued_frames), std::memory_order_release);
  }

  [[nodiscard]] std::uint32_t max_queued_frames() const noexcept {
    return max_queued_frames_.load(std::memory_order_acquire);
  }

  [[nodiscard]] static constexpr std::uint32_t PhysicalCapacity() noexcept {
    return spsc_ring_max_capacity;
  }

  // Producer API: reserve the next writable slot in-place without an intermediate stack copy.
  // Returns nullptr and increments overrun count if the ring has reached max_queued_frames().
  [[nodiscard]] AudioFrame* BeginWrite() noexcept {
    const std::uint32_t w = write_index_.load(std::memory_order_relaxed);
    const std::uint32_t r = read_index_.load(std::memory_order_acquire);
    const std::uint32_t cap = max_queued_frames_.load(std::memory_order_acquire);
    if (static_cast<std::uint32_t>(w - r) >= cap) {
      overruns_.fetch_add(1U, std::memory_order_relaxed);
      return nullptr;
    }
    return &slots_[w & spsc_ring_slot_mask];
  }

  // Producer API: publish the frame previously written into BeginWrite().
  void CommitWrite() noexcept {
    const std::uint32_t w = write_index_.load(std::memory_order_relaxed);
    write_index_.store(w + 1U, std::memory_order_release);
    pushed_frames_.fetch_add(1U, std::memory_order_relaxed);
  }

  // Producer API: push a complete AudioFrame. Returns false on overrun (frame dropped safely).
  [[nodiscard]] bool TryPush(const AudioFrame& frame) noexcept {
    AudioFrame* slot = BeginWrite();
    if (slot == nullptr) {
      return false;
    }
    *slot = frame;
    CommitWrite();
    return true;
  }

  // Consumer API (RT-safe, 0 allocs): pop next AudioFrame if available.
  // Returns false and increments underrun count when empty.
  [[nodiscard]] bool TryPop(AudioFrame* out_frame) noexcept {
    if (out_frame == nullptr) {
      return false;
    }
    const std::uint32_t r = read_index_.load(std::memory_order_relaxed);
    const std::uint32_t w = write_index_.load(std::memory_order_acquire);
    if (w == r) {
      underruns_.fetch_add(1U, std::memory_order_relaxed);
      return false;
    }

    *out_frame = slots_[r & spsc_ring_slot_mask];
    for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
      last_output_sample_[ch] = out_frame->ChannelData(ch)[xaudio_frame_samples - 1U];
    }
    fade_pending_ = true;

    read_index_.store(r + 1U, std::memory_order_release);
    popped_frames_.fetch_add(1U, std::memory_order_relaxed);
    return true;
  }

  // Consumer API (RT-safe, 0 allocs): pop next AudioFrame, or generate a smooth fade-out to
  // silence on underrun so CoreAudio output never clicks or pops.
  // Returns true if a real queued frame was popped, false if an underrun fade/silence occurred.
  [[nodiscard]] bool PopOrFadeOut(AudioFrame* out_frame) noexcept {
    if (out_frame == nullptr) {
      return false;
    }
    if (TryPop(out_frame)) {
      return true;
    }

    FadeOutToSilence(out_frame);
    return false;
  }

  // Consumer API (RT-safe, 0 allocs): smoothly ramp any residual non-zero output sample down to
  // pure silence without incrementing underrun counters (used when all audio clients intentionally
  // disconnect / idle rather than starving an active stream).
  void FadeOutToSilence(AudioFrame* out_frame) noexcept {
    if (out_frame == nullptr) {
      return;
    }
    out_frame->Clear();
    if (fade_pending_) {
      constexpr float inv_fade = 1.0F / static_cast<float>(underrun_fade_samples);
      for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
        const float start_val = last_output_sample_[ch];
        if (start_val != 0.0F) {
          float* dst = out_frame->ChannelData(ch);
          for (std::uint32_t i = 0U; i < underrun_fade_samples; ++i) {
            const float gain =
                1.0F - (static_cast<float>(i + 1U) * inv_fade);  // Smoothly reaches 0.0F.
            dst[i] = start_val * gain;
          }
        }
        last_output_sample_[ch] = 0.0F;
      }
      fade_pending_ = false;
    }
  }

  [[nodiscard]] std::uint32_t QueuedFrames() const noexcept {
    const std::uint32_t w = write_index_.load(std::memory_order_acquire);
    const std::uint32_t r = read_index_.load(std::memory_order_acquire);
    return static_cast<std::uint32_t>(w - r);
  }

  [[nodiscard]] bool Empty() const noexcept { return QueuedFrames() == 0U; }

  // Must only be called while producer and consumer are quiescent (stopped).
  void Reset(bool clear_counters = true) noexcept {
    write_index_.store(0U, std::memory_order_relaxed);
    read_index_.store(0U, std::memory_order_relaxed);
    last_output_sample_.fill(0.0F);
    fade_pending_ = false;
    if (clear_counters) {
      underruns_.store(0U, std::memory_order_relaxed);
      overruns_.store(0U, std::memory_order_relaxed);
      pushed_frames_.store(0U, std::memory_order_relaxed);
      popped_frames_.store(0U, std::memory_order_relaxed);
    }
  }

  // Test helper for deterministic uint32_t wrap-around verification (quiescent only).
  void SetIndicesForTesting(std::uint32_t read_idx, std::uint32_t write_idx) noexcept {
    read_index_.store(read_idx, std::memory_order_relaxed);
    write_index_.store(write_idx, std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint64_t underruns() const noexcept {
    return underruns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t overruns() const noexcept {
    return overruns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t pushed_frames() const noexcept {
    return pushed_frames_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t popped_frames() const noexcept {
    return popped_frames_.load(std::memory_order_relaxed);
  }

 private:
  alignas(audio_cache_line_bytes) std::atomic<std::uint32_t> write_index_{0U};
  std::atomic<std::uint64_t> overruns_{0U};
  std::atomic<std::uint64_t> pushed_frames_{0U};

  alignas(audio_cache_line_bytes) std::atomic<std::uint32_t> read_index_{0U};
  std::atomic<std::uint64_t> underruns_{0U};
  std::atomic<std::uint64_t> popped_frames_{0U};
  std::array<float, xaudio_channels> last_output_sample_{};
  bool fade_pending_ = false;

  alignas(audio_cache_line_bytes) std::atomic<std::uint32_t> max_queued_frames_{
      default_max_queued_frames};

  alignas(audio_cache_line_bytes) std::array<AudioFrame, spsc_ring_max_capacity> slots_{};
};

}  // namespace xello::apu
