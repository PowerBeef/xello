// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/apu/audio_system.h"
#include "xello/apu/spsc_ring_buffer.h"
#include "xello/apu/vdsp_mixer.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace xello::apu {

inline constexpr std::uint32_t default_auhal_buffer_frames = 128U;  // 2.667 ms @ 48 kHz
inline constexpr std::uint32_t min_auhal_buffer_frames = 128U;
inline constexpr std::uint32_t max_auhal_buffer_frames = 256U;  // 5.333 ms @ 48 kHz

struct AuhalDriverConfig {
  std::uint32_t sample_rate_hz = xaudio_sample_rate_hz;
  std::uint32_t requested_buffer_frames = default_auhal_buffer_frames;
  // Minimum SPSC queued frames held before releasing the RT DAC on cold start or post-idle resume.
  // 0 disables pre-roll (immediate drain for raw standalone driver callers);
  // `auto_startup_preroll_frames` scales automatically from `ring_buffer->max_queued_frames()`.
  std::uint32_t startup_preroll_frames = 0U;
  bool force_stereo = false;
  bool mute = false;
  bool headless_only = false;  // Skip CoreAudio hardware init (deterministic CI/unit tests).
  float master_gain = 1.0F;
};

// Pure C++23 opaque wrapper around macOS os_workgroup_join_token_s (zero Obj-C / header leakage).
// Retains the exact os_workgroup_t joined so LeaveDeviceWorkgroup remains safe across hot-swaps.
struct WorkgroupJoinToken {
  alignas(8) std::array<std::byte, 64> storage{};
  void* workgroup = nullptr;
  bool joined = false;
};

// 100% pure C++23 CoreAudio AUHAL (kAudioUnitSubType_HALOutput) real-time output driver.
//
// Invariants:
//  - Zero Obj-C / Swift calls anywhere in this translation unit.
//  - Static C RenderCallback drains SpscAudioRingBuffer through VdspMixer with 0 heap allocations,
//    0 mutexes, 0 logging, and 0 syscalls.
//  - Automatically falls back cleanly to headless mode if no audio output device exists in CI.
class AuhalDriver {
 public:
  explicit AuhalDriver(SpscAudioRingBuffer* ring_buffer) noexcept;
  ~AuhalDriver();

  AuhalDriver(const AuhalDriver&) = delete;
  AuhalDriver& operator=(const AuhalDriver&) = delete;
  AuhalDriver(AuhalDriver&&) = delete;
  AuhalDriver& operator=(AuhalDriver&&) = delete;

  // Starts real hardware CoreAudio AUHAL output, falling back automatically to headless mode
  // if no default audio output device is available.
  bool Start(const AuhalDriverConfig& config = {});

  // Explicitly starts in headless mode (no hardware device opened) for deterministic testing.
  bool StartHeadless(const AuhalDriverConfig& config = {});

  // Stops AUHAL output, disposes AudioUnit, and releases retained os_workgroup_t cleanly.
  void Stop() noexcept;

  // Real-time-safe settings updates (lock-free atomics consumed by RenderCallback).
  void SetMuted(bool muted) noexcept { muted_.store(muted, std::memory_order_release); }
  [[nodiscard]] bool IsMuted() const noexcept { return muted_.load(std::memory_order_acquire); }

  void SetForceStereo(bool force_stereo) noexcept {
    force_stereo_.store(force_stereo, std::memory_order_release);
  }
  [[nodiscard]] bool IsForceStereo() const noexcept {
    return force_stereo_.load(std::memory_order_acquire);
  }

  void SetMasterGain(float gain) noexcept { master_gain_.store(gain, std::memory_order_release); }
  [[nodiscard]] float master_gain() const noexcept {
    return master_gain_.load(std::memory_order_acquire);
  }

  // Marks the driver as intentionally idle when the ring buffer is empty (e.g. cold boot before
  // XAudio2 client registration or title relaunch with 0 active clients) so the RT DAC outputs
  // click-free silence without recording false stream underruns.
  void SetIdleWhenEmpty(bool idle) noexcept {
    idle_when_empty_.store(idle, std::memory_order_release);
  }
  [[nodiscard]] bool IsIdleWhenEmpty() const noexcept {
    return idle_when_empty_.load(std::memory_order_acquire);
  }

  // Configures the RT-safe startup / post-idle pre-roll threshold in 256-sample frames.
  // Pass `auto_startup_preroll_frames` to scale dynamically from
  // `ring_buffer_->max_queued_frames()`, or `0U` to disable pre-roll.
  void SetStartupPrerollFrames(std::uint32_t frames) noexcept {
    startup_preroll_frames_.store(frames, std::memory_order_release);
  }
  [[nodiscard]] std::uint32_t startup_preroll_frames() const noexcept {
    return startup_preroll_frames_.load(std::memory_order_acquire);
  }

  // Invokes the EXACT same allocation-free render body used by CoreAudio's static RenderCallback
  // so unit tests can wrap it in a global `operator new` trap proving 0 heap allocations.
  void RenderForTest(float* out_interleaved, std::uint32_t frame_count) noexcept;

  // Invokes CoreAudio's static C AURenderCallback directly over an interleaved (buffer_count == 1)
  // or non-interleaved (buffer_count > 1) channel pointer list for deterministic RT callback
  // verification (including kAudioUnitRenderAction_OutputIsSilence). Returns true if silence flag
  // was set.
  bool InvokeRenderCallbackForTest(float* const* buffer_ptrs, std::uint32_t buffer_count,
                                   std::uint32_t channels_per_buffer,
                                   std::uint32_t frame_count) noexcept;

  // Allows auxiliary real-time audio threads to join/leave the hardware output device's
  // os_workgroup_t cleanly.
  [[nodiscard]] bool HasDeviceWorkgroup() const noexcept;
  [[nodiscard]] bool JoinDeviceWorkgroup(WorkgroupJoinToken* out_token) const noexcept;
  void LeaveDeviceWorkgroup(WorkgroupJoinToken* token) const noexcept;

  [[nodiscard]] bool IsRunning() const noexcept { return running_.load(std::memory_order_acquire); }
  [[nodiscard]] bool IsHeadless() const noexcept {
    return headless_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t sample_rate_hz() const noexcept {
    return sample_rate_hz_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t output_channels() const noexcept {
    return output_channels_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t hardware_buffer_frames() const noexcept {
    return hardware_buffer_frames_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t device_latency_frames() const noexcept {
    return device_latency_frames_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t device_safety_offset_frames() const noexcept {
    return device_safety_offset_frames_.load(std::memory_order_acquire);
  }

  // Output buffer latency in ms: (hardware_buffer_frames + queued_spsc_samples) / sample_rate.
  // Default cap 12 targets 6 queued frames (32.0 ms ring + 2.67 ms HW buffer = 34.67 ms, absorbing
  // 30-34.7 ms zone-load DPC stalls cleanly under the 45 ms ITU-R A/V sync threshold); explicit
  // low-latency callers passing cap 4 target 2 queued frames (10.67 ms ring).
  [[nodiscard]] double effective_latency_ms() const noexcept;
  [[nodiscard]] double hardware_buffer_latency_ms() const noexcept;
  [[nodiscard]] double last_resample_ratio() const noexcept {
    return last_resample_ratio_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t frames_rendered() const noexcept {
    return frames_rendered_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t render_callbacks() const noexcept {
    return render_callbacks_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t device_epoch() const noexcept {
    return device_epoch_.load(std::memory_order_acquire);
  }

  // Deterministic unit-test hooks for exercising XAudioBridge hardware-counter stall fallback and
  // hot-swap rebasing without depending on host audio hardware behavior.
  void ConfigureSimulatedHardwareForTest(bool live_hw_mode,
                                         std::uint64_t initial_frames = 0U) noexcept;
  void AdvanceSimulatedFramesRenderedForTest(std::uint64_t delta_frames) noexcept;
  void BumpDeviceEpochForTest() noexcept;

 private:
  struct CoreAudioHandles;

  void RenderInternal(float* out_interleaved, std::uint32_t frame_count,
                      std::uint32_t out_channels) noexcept;
  void RenderChunkInternal(float* out_interleaved, std::uint32_t chunk_frames,
                           std::uint32_t out_channels) noexcept;
  void ResetConsumerStreamState() noexcept;

  bool TryStartHardwareLocked(const AuhalDriverConfig& config);
  void TeardownHardwareLocked() noexcept;
  void InstallDevicePropertyListenersLocked(CoreAudioHandles* handles) noexcept;
  void RemoveDevicePropertyListenersLocked(CoreAudioHandles* handles) noexcept;
  void EnsureHotplugQueueLocked() noexcept;
  void InstallDefaultDeviceListener() noexcept;
  void RemoveDefaultDeviceListener() noexcept;
  void EnqueueReconfigureFromListener(bool force_reconfig) noexcept;
  void DrainHotplugWorker() noexcept;
  void HandleDefaultDeviceChanged(bool force_reconfig) noexcept;

  SpscAudioRingBuffer* ring_buffer_ = nullptr;
  VdspMixer mixer_;

  // Pre-allocated scratch and playback state strictly owned by the single RT render thread
  // (0 heap allocations, 0 locks; reset only while the AudioUnit is stopped).
  AudioFrame rt_pop_frame_{};
  alignas(16) std::array<float, mixer_max_block_frames *
                                    max_mixer_output_channels> rt_scratch_interleaved_{};
  bool stream_primed_ = false;
  bool idle_fade_pushed_ = false;
  std::uint32_t idle_tail_remaining_ = 0U;
  std::uint32_t preroll_wait_samples_ = 0U;

  mutable std::mutex hw_lifecycle_mutex_;
  AuhalDriverConfig last_config_{};
  CoreAudioHandles* hw_ = nullptr;
  void* device_workgroup_ = nullptr;  // Retained os_workgroup_t (released via os_release).

  std::atomic<bool> hotplug_listener_installed_{false};
  std::atomic<bool> hotplug_stopping_{false};
  mutable std::mutex hotplug_inflight_mutex_;
  std::condition_variable hotplug_inflight_cv_;
  void* hotplug_queue_ = nullptr;  // Pure C serial dispatch_queue_t (released in ~AuhalDriver).
  std::uint32_t hotplug_callbacks_in_flight_ = 0U;
  bool hotplug_worker_scheduled_ = false;
  bool hotplug_reconfig_pending_ = false;
  bool hotplug_force_reconfig_ = false;

  std::atomic<std::uint32_t> sample_rate_hz_{xaudio_sample_rate_hz};
  std::atomic<std::uint32_t> output_channels_{2U};
  std::atomic<std::uint32_t> hardware_buffer_frames_{default_auhal_buffer_frames};
  std::atomic<std::uint32_t> device_latency_frames_{0U};
  std::atomic<std::uint32_t> device_safety_offset_frames_{0U};

  std::atomic<bool> running_{false};
  std::atomic<bool> headless_{false};
  std::atomic<bool> muted_{false};
  std::atomic<bool> force_stereo_{false};
  std::atomic<bool> idle_when_empty_{false};
  std::atomic<std::uint32_t> startup_preroll_frames_{0U};
  std::atomic<float> master_gain_{1.0F};
  std::atomic<double> last_resample_ratio_{1.0};
  std::atomic<std::uint64_t> frames_rendered_{0U};
  std::atomic<std::uint64_t> render_callbacks_{0U};
  std::atomic<std::uint64_t> device_epoch_{0U};

  friend struct AuhalRenderTrampoline;
};

}  // namespace xello::apu
