// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_driver.h"
#include "xello/apu/spsc_ring_buffer.h"
#include "xello/apu/xaudio_bridge.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/cvar.h"

#include <atomic>
#include <cstdint>
#include <string_view>

namespace xello::apu {

// Typed CVar handles registered into xello::base::CVarRegistry under section "apu".
struct ApuCVars {
  xello::base::CVar<std::uint64_t> max_queued_frames;
  xello::base::CVar<bool> force_stereo;
  xello::base::CVar<bool> mute;
};

// Idempotently registers `apu.max_queued_frames` (default 12), `apu.force_stereo` (default false),
// and `apu.mute` (default false) into CVarRegistry::Instance().
[[nodiscard]] ApuCVars RegisterApuCVars();

struct AuhalAudioConfig {
  bool enable_pump_thread = true;
  bool enable_xma_worker = true;
  bool headless_mode = false;
  bool respect_cvars = true;
  std::uint32_t requested_buffer_frames = default_auhal_buffer_frames;  // 128 frames (2.67 ms)
  std::uint32_t frame_interval_us = default_audio_frame_interval_us;    // 5333 us (5.333 ms)
  std::uint32_t xma_worker_cadence_us = 2667U;
  std::uint32_t max_queued_frames = default_max_queued_frames;  // 12 frames (64.0 ms cap)
  std::uint32_t startup_preroll_frames = auto_startup_preroll_frames;
  std::uint32_t speaker_config = default_speaker_config;
  bool force_stereo = false;
  bool mute = false;
  float master_gain = 1.0F;
};

// Full Phase 6 100% C++23 Apple Silicon CoreAudio AUHAL + Accelerate vDSP + 320-Context XMA2
// implementation of IAudioSystem.
class AuhalAudioSystem final : public IAudioSystem {
 public:
  explicit AuhalAudioSystem(AuhalAudioConfig config = {}) noexcept;
  ~AuhalAudioSystem() override;

  bool Initialize(xello::memory::Memory* memory) override;
  void Shutdown() override;

  bool RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
                      std::uint32_t* out_client_index) override;
  bool UnregisterClient(std::uint32_t client_index) override;
  bool SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) override;

  [[nodiscard]] std::uint32_t GetSpeakerConfig() const noexcept override;
  [[nodiscard]] std::uint64_t frames_submitted() const noexcept override;

  [[nodiscard]] XmaDecoder* xma_decoder() noexcept override { return &xma_decoder_; }
  [[nodiscard]] const XmaDecoder* xma_decoder() const noexcept override { return &xma_decoder_; }

  [[nodiscard]] AudioTelemetry CaptureTelemetry() const noexcept override;

  void SetMuted(bool muted) noexcept override;
  [[nodiscard]] bool IsMuted() const noexcept override;

  void SetForceStereo(bool force_stereo) noexcept override;
  [[nodiscard]] bool IsForceStereo() const noexcept override;

  [[nodiscard]] std::string_view BackendName() const noexcept override { return "auhal"; }

  // Runtime control & CVar synchronization helpers.
  void SetMaxQueuedFrames(std::uint32_t max_queued_frames) noexcept;
  void SetSpeakerConfig(std::uint32_t speaker_config) noexcept;
  void SyncFromCVars() noexcept;
  void PumpOnce();

  [[nodiscard]] bool IsInitialized() const noexcept {
    return initialized_.load(std::memory_order_acquire);
  }
  [[nodiscard]] SpscAudioRingBuffer& ring_buffer() noexcept { return ring_buffer_; }
  [[nodiscard]] const SpscAudioRingBuffer& ring_buffer() const noexcept { return ring_buffer_; }
  [[nodiscard]] AuhalDriver& driver() noexcept { return driver_; }
  [[nodiscard]] const AuhalDriver& driver() const noexcept { return driver_; }
  [[nodiscard]] XAudioBridge& xaudio_bridge() noexcept { return xaudio_bridge_; }
  [[nodiscard]] const XAudioBridge& xaudio_bridge() const noexcept { return xaudio_bridge_; }

 private:
  AuhalAudioConfig config_{};
  ApuCVars cvars_{};
  xello::memory::Memory* memory_ = nullptr;

  SpscAudioRingBuffer ring_buffer_;
  AuhalDriver driver_;
  XmaDecoder xma_decoder_;
  XAudioBridge xaudio_bridge_;

  std::atomic<bool> initialized_{false};
  std::atomic<std::uint32_t> speaker_config_{default_speaker_config};
};

}  // namespace xello::apu
