// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/auhal_audio_system.h"

#include "xello/base/logging.h"

#include <algorithm>

namespace xello::apu {

ApuCVars RegisterApuCVars() {
  auto& reg = xello::base::CVarRegistry::Instance();
  ApuCVars vars{};
  vars.max_queued_frames = reg.Register<std::uint64_t>(
      "apu", "max_queued_frames", static_cast<std::uint64_t>(default_max_queued_frames),
      "Maximum lock-free SPSC queued audio frames (default 12 = 64.0 ms cap, 6-frame cushion)");
  vars.force_stereo = reg.Register<bool>(
      "apu", "force_stereo", false, "Force ITU-R BS.775 5.1 -> stereo downmix via Accelerate vDSP");
  vars.mute = reg.Register<bool>("apu", "mute", false, "Mute all audio output");
  return vars;
}

AuhalAudioSystem::AuhalAudioSystem(AuhalAudioConfig config) noexcept
    : config_(config),
      ring_buffer_(config.max_queued_frames),
      driver_(&ring_buffer_),
      speaker_config_(config.speaker_config) {}

AuhalAudioSystem::~AuhalAudioSystem() {
  Shutdown();
}

bool AuhalAudioSystem::Initialize(xello::memory::Memory* memory) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  memory_ = memory;
  cvars_ = RegisterApuCVars();

  std::uint32_t effective_max_q = config_.max_queued_frames;
  bool effective_force_stereo = config_.force_stereo;
  bool effective_mute = config_.mute;

  if (config_.respect_cvars) {
    if (cvars_.max_queued_frames.IsValid() &&
        cvars_.max_queued_frames.Source() != xello::base::CVarSource::kDefault) {
      effective_max_q = static_cast<std::uint32_t>(
          std::clamp<std::uint64_t>(cvars_.max_queued_frames.Get(), 1ULL, spsc_ring_max_capacity));
    }
    if (cvars_.force_stereo.IsValid() &&
        cvars_.force_stereo.Source() != xello::base::CVarSource::kDefault) {
      effective_force_stereo = cvars_.force_stereo.Get();
    }
    if (cvars_.mute.IsValid() && cvars_.mute.Source() != xello::base::CVarSource::kDefault) {
      effective_mute = cvars_.mute.Get();
    }
  }

  ring_buffer_.Reset(true);
  ring_buffer_.SetMaxQueuedFrames(effective_max_q);
  speaker_config_.store(effective_force_stereo ? stereo_speaker_config : config_.speaker_config,
                        std::memory_order_release);

  // 1. Start CoreAudio AUHAL driver (auto-falls back to headless if no audio device exists).
  AuhalDriverConfig drv_cfg{};
  drv_cfg.sample_rate_hz = xaudio_sample_rate_hz;
  drv_cfg.requested_buffer_frames = config_.requested_buffer_frames;
  drv_cfg.startup_preroll_frames = config_.startup_preroll_frames;
  drv_cfg.force_stereo = effective_force_stereo;
  drv_cfg.mute = effective_mute;
  drv_cfg.headless_only = config_.headless_mode;
  drv_cfg.master_gain = config_.master_gain;

  const bool drv_ok =
      config_.headless_mode ? driver_.StartHeadless(drv_cfg) : driver_.Start(drv_cfg);
  if (!drv_ok) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kApu,
                    "AuhalAudioSystem: failed to start AuhalDriver");
    Shutdown();
    return false;
  }

  // 2. Initialize 320-context XMA/XMA2 hardware decoder & hook 0x7FEA0000 MMIO.
  XmaDecoderConfig xma_cfg{};
  xma_cfg.enable_worker_thread = config_.enable_xma_worker;
  xma_cfg.worker_cadence_us = config_.xma_worker_cadence_us;
  if (!xma_decoder_.Initialize(memory_, xma_cfg)) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kApu,
                    "AuhalAudioSystem: failed to initialize XmaDecoder");
    Shutdown();
    return false;
  }

  // 3. Initialize XAudio2 guest render client bridge (joining AUHAL device workgroup when present).
  XAudioBridgeConfig bridge_cfg{};
  bridge_cfg.enable_pump_thread = config_.enable_pump_thread;
  bridge_cfg.frame_interval_us = config_.frame_interval_us;
  bridge_cfg.startup_preroll_frames = config_.startup_preroll_frames;
  if (!xaudio_bridge_.Initialize(memory_, &ring_buffer_, &driver_, bridge_cfg)) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kApu,
                    "AuhalAudioSystem: failed to initialize XAudioBridge");
    Shutdown();
    return false;
  }

  initialized_.store(true, std::memory_order_release);
  return true;
}

void AuhalAudioSystem::Shutdown() {
  // Strict reverse dependency order:
  //   1. XAudioBridge pump leaves AUHAL os_workgroup_t & stops submitting.
  //   2. XmaDecoder worker leaves AudioWorkInterval, unregisters 0x7FEA0000 MMIO, frees libavcodec.
  //   3. AuhalDriver stops CoreAudio IOProc, disposes AudioUnit, releases os_workgroup_t.
  initialized_.store(false, std::memory_order_release);
  xaudio_bridge_.Shutdown();
  xma_decoder_.Shutdown();
  driver_.Stop();
  memory_ = nullptr;
}

bool AuhalAudioSystem::RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
                                      std::uint32_t* out_client_index) {
  return xaudio_bridge_.RegisterClient(std::move(cb), context_ptr, out_client_index);
}

bool AuhalAudioSystem::UnregisterClient(std::uint32_t client_index) {
  return xaudio_bridge_.UnregisterClient(client_index);
}

bool AuhalAudioSystem::SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) {
  if (config_.respect_cvars) {
    SyncFromCVars();
  }
  return xaudio_bridge_.SubmitFrame(client_index, samples_guest_ptr);
}

std::uint32_t AuhalAudioSystem::GetSpeakerConfig() const noexcept {
  return speaker_config_.load(std::memory_order_acquire);
}

std::uint64_t AuhalAudioSystem::frames_submitted() const noexcept {
  return xaudio_bridge_.frames_submitted();
}

void AuhalAudioSystem::SetMuted(bool muted) noexcept {
  driver_.SetMuted(muted);
}

bool AuhalAudioSystem::IsMuted() const noexcept {
  return driver_.IsMuted();
}

void AuhalAudioSystem::SetForceStereo(bool force_stereo) noexcept {
  driver_.SetForceStereo(force_stereo);
  speaker_config_.store(force_stereo ? stereo_speaker_config : config_.speaker_config,
                        std::memory_order_release);
}

bool AuhalAudioSystem::IsForceStereo() const noexcept {
  return driver_.IsForceStereo();
}

void AuhalAudioSystem::SetMaxQueuedFrames(std::uint32_t max_queued_frames) noexcept {
  ring_buffer_.SetMaxQueuedFrames(max_queued_frames);
}

void AuhalAudioSystem::SetSpeakerConfig(std::uint32_t speaker_config) noexcept {
  speaker_config_.store(speaker_config, std::memory_order_release);
}

void AuhalAudioSystem::SyncFromCVars() noexcept {
  if (cvars_.max_queued_frames.IsValid() &&
      cvars_.max_queued_frames.Source() != xello::base::CVarSource::kDefault) {
    ring_buffer_.SetMaxQueuedFrames(static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>(cvars_.max_queued_frames.Get(), 1ULL, spsc_ring_max_capacity)));
  }
  if (cvars_.force_stereo.IsValid() &&
      cvars_.force_stereo.Source() != xello::base::CVarSource::kDefault) {
    SetForceStereo(cvars_.force_stereo.Get());
  }
  if (cvars_.mute.IsValid() && cvars_.mute.Source() != xello::base::CVarSource::kDefault) {
    driver_.SetMuted(cvars_.mute.Get());
  }
}

void AuhalAudioSystem::PumpOnce() {
  if (config_.respect_cvars) {
    SyncFromCVars();
  }
  xaudio_bridge_.PumpOnce();
}

AudioTelemetry AuhalAudioSystem::CaptureTelemetry() const noexcept {
  const XmaDecoderStats xma = xma_decoder_.CaptureStats();
  return AudioTelemetry{
      .latency_ms = driver_.effective_latency_ms(),
      .underruns = ring_buffer_.underruns(),
      .overruns = ring_buffer_.overruns(),
      .frames_rendered = driver_.frames_rendered(),
      .frames_submitted = xaudio_bridge_.frames_submitted(),
      .xma_contexts_active = xma.contexts_active,
      .xma_packets_decoded = xma.packets_decoded,
      .xma_frames_decoded = xma.frames_decoded,
      .xma_muted_contexts = xma.muted_contexts,
      .workgroup_joined = xaudio_bridge_.IsWorkgroupJoined(),
      .work_interval_active = xma.work_interval_active,
      .headless_fallback = driver_.IsHeadless(),
      .hardware_buffer_frames = driver_.hardware_buffer_frames(),
      .queued_frames = ring_buffer_.QueuedFrames(),
      .resample_ratio = driver_.last_resample_ratio(),
  };
}

}  // namespace xello::apu
