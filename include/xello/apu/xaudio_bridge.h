// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/apu/audio_system.h"
#include "xello/apu/spsc_ring_buffer.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::apu {

class AuhalDriver;

struct XAudioBridgeConfig {
  bool enable_pump_thread = true;
  std::uint32_t frame_interval_us = default_audio_frame_interval_us;  // 5333 us (256 / 48 kHz)
  std::uint32_t startup_preroll_frames = auto_startup_preroll_frames;
};

// Bridges Xbox 360 XAudio2 render clients (up to 8 slots via XAudioRegisterRenderDriverClient)
// to the lock-free SpscAudioRingBuffer, driving guest callbacks on the exact 5.333 ms cadence
// on QOS_CLASS_USER_INTERACTIVE (outside the CoreAudio hardware RT os_workgroup_t) and mixing all
// active clients into one 256-sample frame per quantum.
class XAudioBridge {
 public:
  XAudioBridge() = default;
  ~XAudioBridge();

  XAudioBridge(const XAudioBridge&) = delete;
  XAudioBridge& operator=(const XAudioBridge&) = delete;
  XAudioBridge(XAudioBridge&&) = delete;
  XAudioBridge& operator=(XAudioBridge&&) = delete;

  bool Initialize(xello::memory::Memory* memory, SpscAudioRingBuffer* ring_buffer,
                  AuhalDriver* driver, const XAudioBridgeConfig& config = {});
  void Shutdown() noexcept;

  bool RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
                      std::uint32_t* out_client_index);
  bool UnregisterClient(std::uint32_t client_index);

  // Reads guest big-endian 6-ch x 256-sample float32 frame from guest RAM, byte-swaps to
  // host-endian planar float32, and pushes into the lock-free SpscAudioRingBuffer.
  bool SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr);

  // Direct host-endian planar frame submission for deterministic testing and synthetic audio.
  bool SubmitHostFrame(const AudioFrame& frame) noexcept;

  void StartPumpThread();
  void StopPumpThread() noexcept;
  void PumpOnce();

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsPumpThreadRunning() const noexcept;
  [[nodiscard]] bool IsWorkgroupJoined() const noexcept {
    return workgroup_joined_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t active_client_count() const noexcept;
  [[nodiscard]] std::uint64_t frames_submitted() const noexcept {
    return frames_submitted_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t callbacks_invoked() const noexcept {
    return callbacks_invoked_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t last_submitted_samples_ptr(std::uint32_t client_index) const noexcept;

 private:
  struct ClientSlot {
    bool active = false;
    AudioClientCallback callback;
    std::uint32_t context_ptr = 0U;
    std::uint32_t last_samples_ptr = 0U;
    std::uint64_t frames_submitted = 0U;
  };

  void PumpThreadMain();
  void FlushMixQuantumLocked(bool mark_stream_active = true) noexcept;
  [[nodiscard]] std::uint32_t ActiveClientMaskLocked() const noexcept;

  XAudioBridgeConfig config_{};
  xello::memory::Memory* memory_ = nullptr;
  SpscAudioRingBuffer* ring_buffer_ = nullptr;
  AuhalDriver* driver_ = nullptr;

  std::atomic<bool> initialized_{false};
  std::atomic<bool> workgroup_joined_{false};
  std::atomic<std::uint64_t> frames_submitted_{0U};
  std::atomic<std::uint64_t> callbacks_invoked_{0U};

  // Strict lock ordering invariant: always acquire clients_mutex_ BEFORE producer_mutex_.
  mutable std::mutex clients_mutex_;
  std::array<ClientSlot, max_audio_clients> clients_{};

  // Serializes multi-threaded guest SubmitFrame producers onto the SPSC producer side and guards
  // memory_/ring_buffer_ against concurrent Shutdown(). Never touched by CoreAudio AUHAL RT thread!
  std::mutex producer_mutex_;
  std::array<std::uint8_t, xaudio_frame_bytes> guest_staging_bytes_{};
  AudioFrame client_staging_frame_{};
  AudioFrame mix_accum_frame_{};
  std::uint32_t mix_submitted_mask_ = 0U;
  bool mix_has_samples_ = false;
  std::uint32_t pump_quantum_depth_ = 0U;

  std::atomic<bool> pump_stop_atomic_{false};
  mutable std::mutex pump_mutex_;
  std::condition_variable pump_cv_;
  bool pump_stop_requested_ = false;
  bool pump_running_ = false;
  std::thread pump_thread_;
};

}  // namespace xello::apu
