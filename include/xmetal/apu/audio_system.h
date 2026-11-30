// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <thread>

namespace xmetal::memory {
class Memory;
}  // namespace xmetal::memory

namespace xmetal::apu {

inline constexpr std::uint32_t max_audio_clients = 8U;
inline constexpr std::uint32_t xaudio_sample_rate_hz = 48000U;
inline constexpr std::uint32_t xaudio_frame_samples = 256U;
inline constexpr std::uint32_t default_audio_frame_interval_us =
    5333U;                                                            // 256 / 48000 s (~5.333 ms)
inline constexpr std::uint32_t default_speaker_config = 0x00010001U;  // Standard Xbox 360 config

// Callback invoked when the audio backend is ready for the next 256-sample render frame.
using AudioClientCallback = std::function<void(std::uint32_t context_ptr)>;

// Pure C++23 audio subsystem interface (zero CoreAudio/AudioToolbox/Obj-C headers exposed to
// kernel).
class IAudioSystem {
 public:
  IAudioSystem() = default;
  virtual ~IAudioSystem() = default;
  IAudioSystem(const IAudioSystem&) = delete;
  IAudioSystem& operator=(const IAudioSystem&) = delete;
  IAudioSystem(IAudioSystem&&) = delete;
  IAudioSystem& operator=(IAudioSystem&&) = delete;

  virtual bool Initialize(xmetal::memory::Memory* memory) {
    (void)memory;
    return true;
  }
  virtual void Shutdown() {}

  virtual bool RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
                              std::uint32_t* out_client_index) {
    (void)cb;
    (void)context_ptr;
    (void)out_client_index;
    return false;
  }
  virtual bool UnregisterClient(std::uint32_t client_index) {
    (void)client_index;
    return false;
  }
  virtual bool SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) {
    (void)client_index;
    (void)samples_guest_ptr;
    return false;
  }

  [[nodiscard]] virtual std::uint32_t GetSpeakerConfig() const noexcept {
    return default_speaker_config;
  }
  [[nodiscard]] virtual std::uint64_t frames_submitted() const noexcept { return 0U; }

  [[nodiscard]] virtual std::string_view BackendName() const noexcept = 0;
  [[nodiscard]] std::string_view backend_name() const noexcept { return BackendName(); }
};

struct NullAudioConfig {
  bool enable_pump_thread = true;
  std::uint32_t frame_interval_us = default_audio_frame_interval_us;
  std::uint32_t speaker_config = default_speaker_config;
};

// Headless audio backend managing up to 8 XAudio client slots and an optional 5.333 ms
// (256-sample @ 48 kHz) frame-callback pump thread.
class NullAudioSystem final : public IAudioSystem {
 public:
  explicit NullAudioSystem(NullAudioConfig config = {}) noexcept;
  ~NullAudioSystem() override;

  bool Initialize(xmetal::memory::Memory* memory) override;
  void Shutdown() override;

  bool RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
                      std::uint32_t* out_client_index) override;
  bool UnregisterClient(std::uint32_t client_index) override;
  bool SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) override;

  [[nodiscard]] std::uint32_t GetSpeakerConfig() const noexcept override;
  [[nodiscard]] std::uint64_t frames_submitted() const noexcept override;
  [[nodiscard]] std::string_view BackendName() const noexcept override;

  // Pump & diagnostic helpers for headless execution and deterministic testing.
  void StartPumpThread();
  void StopPumpThread() noexcept;
  void PumpOnce();
  void SetSpeakerConfig(std::uint32_t speaker_config) noexcept;

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsPumpThreadRunning() const noexcept;
  [[nodiscard]] std::uint32_t active_client_count() const noexcept;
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

  NullAudioConfig config_{};
  xmetal::memory::Memory* memory_ = nullptr;
  std::atomic<bool> initialized_{false};
  std::atomic<std::uint32_t> speaker_config_{default_speaker_config};
  std::atomic<std::uint64_t> frames_submitted_{0U};
  std::atomic<std::uint64_t> callbacks_invoked_{0U};

  mutable std::mutex clients_mutex_;
  std::array<ClientSlot, max_audio_clients> clients_{};

  mutable std::mutex pump_mutex_;
  std::condition_variable pump_cv_;
  bool pump_stop_requested_ = false;
  bool pump_running_ = false;
  std::thread pump_thread_;
};

std::string_view ModuleName() noexcept;
[[nodiscard]] unsigned AvcodecLibraryVersion() noexcept;
[[nodiscard]] unsigned AvutilLibraryVersion() noexcept;
[[nodiscard]] bool HasXma2Decoder() noexcept;

}  // namespace xmetal::apu
