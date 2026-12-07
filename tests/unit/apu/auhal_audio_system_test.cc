// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/auhal_audio_system.h"

#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>

namespace {

using xello::apu::AuhalAudioConfig;
using xello::apu::AuhalAudioSystem;
using xello::memory::Memory;
using xello::memory::MemoryConfig;
using xello::memory::PageAccess;

template <typename Pred>
bool WaitUntil(Pred&& pred, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return pred();
}

}  // namespace

TEST_CASE("AuhalAudioSystem full lifecycle, guest frame submit, CVars, and latency <= 10.67 ms",
          "[apu][auhal]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t samples_guest = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(samples_guest != 0U);

  // Fill guest RAM with big-endian 6-channel x 256-sample planar float32 sine wave.
  std::array<std::uint8_t, xello::apu::xaudio_frame_bytes> guest_frame_be{};
  for (std::uint32_t ch = 0U; ch < xello::apu::xaudio_channels; ++ch) {
    for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
      const float s = (ch < 2U) ? (0.25F * std::sin(0.1F * static_cast<float>(i))) : 0.0F;
      const std::size_t idx = (static_cast<std::size_t>(ch) * xello::apu::xaudio_frame_samples) + i;
      xello::base::StoreBigEndian<float>(guest_frame_be.data() + (idx * sizeof(float)), s);
    }
  }
  mem.CopyToGuest(samples_guest, guest_frame_be.data(), guest_frame_be.size());

  // 1. Headless deterministic lifecycle test (exercises full pipeline + latency KPI).
  {
    xello::apu::ApuCVars pre_cvars = xello::apu::RegisterApuCVars();
    pre_cvars.max_queued_frames.ResetToDefault();
    pre_cvars.force_stereo.ResetToDefault();
    pre_cvars.mute.ResetToDefault();

    AuhalAudioConfig cfg{};
    cfg.headless_mode = true;
    cfg.enable_pump_thread = false;
    cfg.enable_xma_worker = true;
    cfg.requested_buffer_frames = 128U;  // 2.67 ms hardware buffer
    cfg.max_queued_frames = 4U;
    cfg.force_stereo = true;
    cfg.respect_cvars = true;

    AuhalAudioSystem apu(cfg);
    CHECK(apu.BackendName() == "auhal");
    CHECK(apu.backend_name() == "auhal");
    REQUIRE(apu.Initialize(&mem));
    CHECK(apu.IsInitialized());
    CHECK(apu.xma_decoder() != nullptr);
    CHECK(apu.xma_decoder()->IsMmioRegistered());
    CHECK(apu.GetSpeakerConfig() == xello::apu::stereo_speaker_config);

    // Verify CVars were registered cleanly.
    auto& reg = xello::base::CVarRegistry::Instance();
    CHECK(reg.Find("apu.max_queued_frames").has_value());
    CHECK(reg.Find("apu.force_stereo").has_value());
    CHECK(reg.Find("apu.mute").has_value());

    std::uint32_t client_idx = 0xFFU;
    std::atomic<std::uint32_t> cb_hits{0U};
    REQUIRE(apu.RegisterClient(
        [&](std::uint32_t ctx_ptr) {
          CHECK(ctx_ptr == 0x82001234U);
          cb_hits.fetch_add(1U, std::memory_order_acq_rel);
          CHECK(apu.SubmitFrame(client_idx, samples_guest));
        },
        0x82001234U, &client_idx));
    CHECK(client_idx == 0U);

    // Pump 1 frame (1 queued frame + 128-frame HW buffer = 8.00 ms <= 10.67 ms!).
    // With max_queued_frames = 4, auto startup pre-roll is 2 frames, so 1 frame holds silence
    // cleanly with 0 underruns until the 2nd quantum arrives.
    apu.PumpOnce();
    CHECK(cb_hits.load() == 1U);
    CHECK(apu.frames_submitted() == 1U);
    CHECK(apu.ring_buffer().QueuedFrames() == 1U);

    CHECK_FALSE(apu.xma_decoder()->IsWorkIntervalActive());

    const auto telem = apu.CaptureTelemetry();
    INFO("Measured steady-state latency_ms=" << telem.latency_ms);
    CHECK(telem.latency_ms <= 10.67);
    CHECK(telem.hardware_buffer_frames == 128U);
    CHECK(telem.queued_frames == 1U);
    CHECK(telem.frames_submitted == 1U);
    CHECK_FALSE(telem.work_interval_active);
    CHECK(telem.headless_fallback);
    CHECK(telem.xma_muted_contexts == 0U);

    // Pump 2nd frame to satisfy cap=4 pre-roll (2 frames), then drain via RenderForTest and verify
    // non-zero audio signal came out of guest RAM with 0 underruns!
    apu.PumpOnce();
    CHECK(apu.ring_buffer().QueuedFrames() == 2U);
    REQUIRE(apu.driver().output_channels() == 2U);
    std::array<float, 256U * 2U> rendered{};
    apu.driver().RenderForTest(rendered.data(), 256U);
    float peak = 0.0F;
    for (const float s : rendered) {
      peak = std::max(peak, std::abs(s));
    }
    CHECK(peak > 0.1F);
    CHECK(apu.ring_buffer().underruns() == 0U);

    // Runtime mute & stereo toggles (SetForceStereo syncs Xbox 360 speaker_config_).
    apu.SetMuted(true);
    CHECK(apu.IsMuted());
    apu.SetForceStereo(false);
    CHECK_FALSE(apu.IsForceStereo());
    CHECK(apu.GetSpeakerConfig() == xello::apu::default_speaker_config);
    apu.SetForceStereo(true);
    CHECK(apu.IsForceStereo());
    CHECK(apu.GetSpeakerConfig() == xello::apu::stereo_speaker_config);
    apu.SetForceStereo(false);
    CHECK_FALSE(apu.IsForceStereo());
    CHECK(apu.GetSpeakerConfig() == xello::apu::default_speaker_config);
    apu.SetMaxQueuedFrames(6U);
    CHECK(apu.ring_buffer().max_queued_frames() == 6U);
    apu.SetSpeakerConfig(0x0000003FU);
    CHECK(apu.GetSpeakerConfig() == 0x0000003FU);

    REQUIRE(apu.UnregisterClient(client_idx));
    CHECK_FALSE(apu.UnregisterClient(client_idx));

    // Exercise CVar overrides (Initialize + SyncFromCVars) and XAudioBridge 8-slot + host frame
    // API.
    CHECK(reg.Set<std::uint64_t>("apu.max_queued_frames", 6ULL));
    CHECK(reg.Set<bool>("apu.force_stereo", true));
    CHECK(reg.Set<bool>("apu.mute", true));
    apu.SyncFromCVars();
    CHECK(apu.IsMuted());
    CHECK(apu.IsForceStereo());
    CHECK(apu.ring_buffer().max_queued_frames() == 6U);

    // Re-initialize picks up non-default CVars cleanly.
    REQUIRE(apu.Initialize(&mem));
    CHECK(apu.IsMuted());
    CHECK(apu.IsForceStereo());
    CHECK(apu.ring_buffer().max_queued_frames() == 6U);

    // Reset CVars back to default so subsequent tests stay clean.
    pre_cvars.max_queued_frames.ResetToDefault();
    pre_cvars.force_stereo.ResetToDefault();
    pre_cvars.mute.ResetToDefault();

    // Fill all 8 XAudioBridge slots + verify 9th rejected + invalid/null/silent SubmitFrame.
    CHECK_FALSE(apu.RegisterClient({}, 0U, nullptr));
    for (std::uint32_t s = 0U; s < xello::apu::max_audio_clients; ++s) {
      std::uint32_t idx = 0xFFU;
      REQUIRE(apu.RegisterClient({}, 0x1000U + s, &idx));
      CHECK(idx == s);
    }
    CHECK(apu.xaudio_bridge().active_client_count() == xello::apu::max_audio_clients);
    std::uint32_t overflow_idx = 0U;
    CHECK_FALSE(apu.RegisterClient({}, 0U, &overflow_idx));
    CHECK(apu.SubmitFrame(0U, 0U));  // Silent frame path (guest ptr == 0).
    CHECK(apu.xaudio_bridge().last_submitted_samples_ptr(0U) == 0U);
    CHECK(apu.xaudio_bridge().last_submitted_samples_ptr(99U) == 0U);
    CHECK_FALSE(apu.SubmitFrame(99U, samples_guest));
    CHECK_FALSE(apu.UnregisterClient(99U));
    REQUIRE(apu.UnregisterClient(7U));
    CHECK_FALSE(apu.SubmitFrame(7U, samples_guest));

    xello::apu::AudioFrame host_frame{};
    host_frame.samples.fill(0.2F);
    CHECK(apu.xaudio_bridge().SubmitHostFrame(host_frame));

    // Exercise CoreAudio static AURenderCallback directly (interleaved + non-interleaved + mute).
    apu.SetMuted(false);
    std::array<float, 128U * 2U> interleaved_cb{};
    float* inter_ptr = interleaved_cb.data();
    CHECK_FALSE(apu.driver().InvokeRenderCallbackForTest(&inter_ptr, 1U, 2U, 128U));

    std::array<float, 128U> planar_l{};
    std::array<float, 128U> planar_r{};
    std::array<float*, 2> planar_ptrs{planar_l.data(), planar_r.data()};
    apu.SetMuted(true);
    CHECK(apu.driver().InvokeRenderCallbackForTest(planar_ptrs.data(), 2U, 1U, 128U));
    CHECK(planar_l[0U] == 0.0F);
    CHECK_FALSE(apu.driver().InvokeRenderCallbackForTest(nullptr, 1U, 2U, 128U));

    // Exercise driver utility getters & workgroup no-op in headless mode.
    apu.driver().SetMasterGain(0.75F);
    CHECK(apu.driver().master_gain() == Catch::Approx(0.75F));
    CHECK(apu.driver().hardware_buffer_latency_ms() == Catch::Approx(128.0 * 1000.0 / 48000.0));
    CHECK(apu.driver().device_latency_frames() == 0U);
    CHECK(apu.driver().device_safety_offset_frames() == 0U);
    xello::apu::WorkgroupJoinToken tok{};
    CHECK_FALSE(apu.driver().JoinDeviceWorkgroup(&tok));
    CHECK_FALSE(apu.driver().JoinDeviceWorkgroup(nullptr));
    apu.driver().LeaveDeviceWorkgroup(&tok);

    // Exercise null-ring driver safety path (StartHeadless({}) defaults to 6ch 5.1 output).
    xello::apu::AuhalDriver null_ring_drv(nullptr);
    REQUIRE(null_ring_drv.StartHeadless({}));
    std::array<float, 64U * xello::apu::max_mixer_output_channels> null_ring_out{};
    null_ring_drv.RenderForTest(null_ring_out.data(), 64U);
    null_ring_drv.RenderForTest(nullptr, 64U);
    CHECK(null_ring_drv.effective_latency_ms() <= 10.67);
    null_ring_drv.Stop();

    apu.Shutdown();
    CHECK_FALSE(apu.IsInitialized());
    CHECK_FALSE(apu.xma_decoder()->IsMmioRegistered());
    // Idempotent second shutdown.
    apu.Shutdown();
  }

  // 2. Live CoreAudio AUHAL hardware init + real pump thread test (auto-falls back cleanly
  //    in headless CI if no hardware output device is present; always muted so test is silent!).
  {
    AuhalAudioConfig hw_cfg{};
    hw_cfg.headless_mode = false;
    hw_cfg.enable_pump_thread = true;
    hw_cfg.enable_xma_worker = true;
    hw_cfg.requested_buffer_frames = 128U;
    hw_cfg.frame_interval_us = xello::apu::default_audio_frame_interval_us;  // 5.333 ms
    hw_cfg.mute = true;  // Silent during automated test execution!
    hw_cfg.respect_cvars = false;

    AuhalAudioSystem hw_apu(hw_cfg);
    REQUIRE(hw_apu.Initialize(&mem));

    std::uint32_t client_idx = 0xFFU;
    std::atomic<std::uint32_t> pump_count{0U};
    REQUIRE(hw_apu.RegisterClient(
        [&](std::uint32_t) {
          pump_count.fetch_add(1U, std::memory_order_acq_rel);
          (void)hw_apu.SubmitFrame(client_idx, samples_guest);
        },
        0U, &client_idx));

    REQUIRE(WaitUntil(
        [&]() {
          return pump_count.load(std::memory_order_acquire) >= 4U &&
                 hw_apu.frames_submitted() >= 4U;
        },
        std::chrono::milliseconds(500)));
    CHECK(hw_apu.xaudio_bridge().IsPumpThreadRunning());
    CHECK(hw_apu.frames_submitted() >= 4U);

    const auto hw_telem = hw_apu.CaptureTelemetry();
    INFO("Hardware AUHAL headless_fallback="
         << hw_telem.headless_fallback << " hw_buf=" << hw_telem.hardware_buffer_frames
         << " latency_ms=" << hw_telem.latency_ms << " workgroup_joined="
         << hw_telem.workgroup_joined << " work_interval_active=" << hw_telem.work_interval_active);
    CHECK(hw_telem.hardware_buffer_frames >= 16U);
    CHECK(hw_telem.hardware_buffer_frames <= 512U);
    CHECK(hw_telem.xma_muted_contexts == 0U);

    const auto stop_t0 = std::chrono::steady_clock::now();
    hw_apu.Shutdown();
    const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - stop_t0)
                             .count();
    CHECK(stop_ms < 500);
    CHECK_FALSE(hw_apu.xaudio_bridge().IsPumpThreadRunning());
  }
}

TEST_CASE(
    "Sprint11: AuhalDriver idle-when-empty cold boot and client disconnect produce zero false "
    "underruns",
    "[apu][auhal][sprint11]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  AuhalAudioConfig cfg{};
  cfg.headless_mode = true;
  cfg.enable_pump_thread = false;
  cfg.enable_xma_worker = false;
  cfg.requested_buffer_frames = 128U;
  cfg.force_stereo = true;
  cfg.respect_cvars = false;

  AuhalAudioSystem apu(cfg);
  REQUIRE(apu.Initialize(&mem));

  // 1. Cold boot before any XAudio2 client submits a frame: 20 RT callbacks produce pure silence
  //    with 0 false underruns.
  std::array<float, 128U * 2U> out{};
  for (int i = 0; i < 20; ++i) {
    out.fill(1.0F);
    apu.driver().RenderForTest(out.data(), 128U);
    for (const float s : out) {
      CHECK(s == 0.0F);
    }
  }
  CHECK(apu.ring_buffer().underruns() == 0U);

  // 2. Register client, submit 4 frames (reaching default pre-roll = 4), render active audio,
  //    then disconnect all clients and drain cleanly -> smooth fade-out to silence with 0 false
  //    underruns.
  std::uint32_t client_idx = 0xFFU;
  REQUIRE(apu.RegisterClient({}, 0U, &client_idx));
  xello::apu::AudioFrame tone{};
  tone.samples.fill(0.25F);
  for (int i = 0; i < 4; ++i) {
    REQUIRE(apu.xaudio_bridge().SubmitHostFrame(tone));
  }

  apu.driver().RenderForTest(out.data(), 128U);
  float active_peak = 0.0F;
  for (const float s : out) {
    active_peak = std::max(active_peak, std::abs(s));
  }
  CHECK(active_peak > 0.1F);
  CHECK(apu.ring_buffer().underruns() == 0U);

  REQUIRE(apu.UnregisterClient(client_idx));
  CHECK(apu.driver().IsIdleWhenEmpty());
  for (int i = 0; i < 16; ++i) {
    apu.driver().RenderForTest(out.data(), 128U);
  }
  CHECK(apu.ring_buffer().underruns() == 0U);
  for (const float s : out) {
    CHECK(s == 0.0F);
  }

  // 3. Real active-stream starvation (client registered + stream primed, then ring starved)
  //    MUST still record a genuine underrun!
  REQUIRE(apu.RegisterClient({}, 0U, &client_idx));
  for (int i = 0; i < 4; ++i) {
    REQUIRE(apu.xaudio_bridge().SubmitHostFrame(tone));
  }
  CHECK_FALSE(apu.driver().IsIdleWhenEmpty());
  for (int i = 0; i < 14; ++i) {
    apu.driver().RenderForTest(out.data(), 128U);
  }
  CHECK(apu.ring_buffer().underruns() > 0U);

  REQUIRE(apu.UnregisterClient(client_idx));
  apu.Shutdown();
}

TEST_CASE(
    "Sprint14: Startup pre-roll holds clean silence until cushion is reached and re-arms after "
    "idle gap with 0 underruns",
    "[apu][auhal][sprint14]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  AuhalAudioConfig cfg{};
  cfg.headless_mode = true;
  cfg.enable_pump_thread = false;
  cfg.enable_xma_worker = false;
  cfg.requested_buffer_frames = 128U;
  cfg.force_stereo = true;
  cfg.respect_cvars = false;

  AuhalAudioSystem apu(cfg);
  REQUIRE(apu.Initialize(&mem));
  REQUIRE(apu.ring_buffer().max_queued_frames() == xello::apu::default_max_queued_frames);

  std::uint32_t client_idx = 0xFFU;
  REQUIRE(apu.RegisterClient({}, 0U, &client_idx));

  xello::apu::AudioFrame tone{};
  tone.samples.fill(0.35F);

  // 1. Push frames 1..3 (< 4-frame default pre-roll): even 256-sample RT callbacks MUST output
  //    pure silence, preserve queued frames in the ring, and record 0 underruns!
  std::array<float, 256U * 2U> out256{};
  for (std::uint32_t f = 1U; f < xello::apu::default_startup_preroll_frames; ++f) {
    REQUIRE(apu.xaudio_bridge().SubmitHostFrame(tone));
    CHECK(apu.ring_buffer().QueuedFrames() == f);
    out256.fill(1.0F);
    apu.driver().RenderForTest(out256.data(), 256U);
    for (const float s : out256) {
      CHECK(s == 0.0F);
    }
    CHECK(apu.ring_buffer().QueuedFrames() == f);
    CHECK(apu.ring_buffer().underruns() == 0U);
  }

  // 2. Push frame 4 (reaches 4-frame pre-roll): next callback immediately releases DAC into
  //    uninterrupted playback with 0 underruns!
  REQUIRE(apu.xaudio_bridge().SubmitHostFrame(tone));
  CHECK(apu.ring_buffer().QueuedFrames() == xello::apu::default_startup_preroll_frames);
  apu.driver().RenderForTest(out256.data(), 256U);
  float peak = 0.0F;
  for (const float s : out256) {
    peak = std::max(peak, std::abs(s));
  }
  CHECK(peak > 0.1F);
  CHECK(apu.ring_buffer().underruns() == 0U);

  // 3. Unregister client and drain to complete idle -> verify pre-roll re-arms cleanly on the
  //    next stream after an idle gap!
  REQUIRE(apu.UnregisterClient(client_idx));
  for (int i = 0; i < 10; ++i) {
    apu.driver().RenderForTest(out256.data(), 256U);
  }
  CHECK(apu.ring_buffer().underruns() == 0U);
  for (const float s : out256) {
    CHECK(s == 0.0F);
  }

  REQUIRE(apu.RegisterClient({}, 0U, &client_idx));
  REQUIRE(apu.xaudio_bridge().SubmitHostFrame(tone));
  out256.fill(1.0F);
  apu.driver().RenderForTest(out256.data(), 256U);
  for (const float s : out256) {
    CHECK(s == 0.0F);
  }
  CHECK(apu.ring_buffer().QueuedFrames() == 1U);
  CHECK(apu.ring_buffer().underruns() == 0U);

  for (std::uint32_t f = 1U; f < xello::apu::default_startup_preroll_frames; ++f) {
    REQUIRE(apu.xaudio_bridge().SubmitHostFrame(tone));
  }
  apu.driver().RenderForTest(out256.data(), 256U);
  float resume_peak = 0.0F;
  for (const float s : out256) {
    resume_peak = std::max(resume_peak, std::abs(s));
  }
  CHECK(resume_peak > 0.1F);
  CHECK(apu.ring_buffer().underruns() == 0U);

  REQUIRE(apu.UnregisterClient(client_idx));
  apu.Shutdown();
}

TEST_CASE(
    "Sprint14: Simulated 30 ms guest audio DPC stall mid-stream is absorbed cleanly with 0 "
    "underruns and smooth cushion recovery",
    "[apu][auhal][sprint14]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t samples_guest = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(samples_guest != 0U);

  std::array<std::uint8_t, xello::apu::xaudio_frame_bytes> guest_frame_be{};
  for (std::uint32_t ch = 0U; ch < xello::apu::xaudio_channels; ++ch) {
    for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
      const float s = (ch < 2U) ? 0.35F : 0.0F;
      const std::size_t idx = (static_cast<std::size_t>(ch) * xello::apu::xaudio_frame_samples) + i;
      xello::base::StoreBigEndian<float>(guest_frame_be.data() + (idx * sizeof(float)), s);
    }
  }
  mem.CopyToGuest(samples_guest, guest_frame_be.data(), guest_frame_be.size());

  // 1. Deterministic RT-callback verification across both 128-sample (2.67 ms) and 256-sample
  //    (5.33 ms) CoreAudio buffer sizes and both 128-sample reservoir phases:
  //    A full 30+ ms stall (1,536 samples = 32.0 ms rendered with ZERO pushes) at the default
  //    6-frame steady-state cushion MUST produce 0 underruns, continuous audio, and 0 overruns
  //    when the guest bursts its 6 caught-up frames on recovery!
  for (const std::uint32_t hw_chunk : {128U, 256U}) {
    for (const int extra_phase_cb : {0, 1}) {
      AuhalAudioConfig cfg{};
      cfg.headless_mode = true;
      cfg.enable_pump_thread = false;
      cfg.enable_xma_worker = false;
      cfg.requested_buffer_frames = hw_chunk;
      cfg.force_stereo = true;
      cfg.respect_cvars = false;

      AuhalAudioSystem apu(cfg);
      REQUIRE(apu.Initialize(&mem));

      std::uint32_t client_idx = 0xFFU;
      REQUIRE(apu.RegisterClient({}, 0U, &client_idx));

      // Prime to steady state: push initial frames and step in lockstep so ring holds exactly
      // ComputeTargetQueuedFrames(12) == 6 frames while the mixer reservoir is warmed.
      for (std::uint32_t i = 0U; i < xello::apu::default_target_queued_frames + 2U; ++i) {
        REQUIRE(apu.SubmitFrame(client_idx, samples_guest));
      }
      std::array<float, 256U * 2U> out{};
      const std::uint32_t warmup_cbs =
          (hw_chunk == 128U) ? (4U + static_cast<std::uint32_t>(extra_phase_cb)) : 2U;
      for (std::uint32_t c = 0U; c < warmup_cbs; ++c) {
        apu.driver().RenderForTest(out.data(), hw_chunk);
      }
      while (apu.ring_buffer().QueuedFrames() < xello::apu::default_target_queued_frames) {
        REQUIRE(apu.SubmitFrame(client_idx, samples_guest));
      }
      REQUIRE(apu.ring_buffer().QueuedFrames() == xello::apu::default_target_queued_frames);
      REQUIRE(apu.ring_buffer().underruns() == 0U);

      // Simulate a 32.0 ms (> 30 ms) guest audio DPC stall: 1,536 samples rendered with ZERO
      // guest submissions!
      const std::uint32_t stall_cbs = 1536U / hw_chunk;  // 12 x 128 or 6 x 256 = 32.0 ms
      for (std::uint32_t c = 0U; c < stall_cbs; ++c) {
        apu.driver().RenderForTest(out.data(), hw_chunk);
        float block_peak = 0.0F;
        for (std::uint32_t i = 0U; i < hw_chunk * 2U; ++i) {
          block_peak = std::max(block_peak, std::abs(out[i]));
        }
        CHECK(block_peak > 0.1F);  // Uninterrupted audio across the entire 32 ms stall!
      }
      CHECK(apu.ring_buffer().underruns() == 0U);
      CHECK(apu.ring_buffer().overruns() == 0U);

      // Guest DPC wakes up and bursts its 6 caught-up frames -> cap 12 absorbs with 0 overruns!
      for (int b = 0; b < 6; ++b) {
        CHECK(apu.SubmitFrame(client_idx, samples_guest));
      }
      CHECK(apu.ring_buffer().overruns() == 0U);

      // Resume normal 1:1 streaming and verify smooth continuous playback.
      for (int q = 0; q < 8; ++q) {
        const std::uint32_t cbs_per_q = xello::apu::xaudio_frame_samples / hw_chunk;
        for (std::uint32_t c = 0U; c < cbs_per_q; ++c) {
          apu.driver().RenderForTest(out.data(), hw_chunk);
        }
        CHECK(apu.SubmitFrame(client_idx, samples_guest));
      }
      CHECK(apu.ring_buffer().underruns() == 0U);
      CHECK(apu.ring_buffer().overruns() == 0U);

      REQUIRE(apu.UnregisterClient(client_idx));
      apu.Shutdown();
    }
  }

  // 2. Live multi-threaded XAudioBridge::PumpThreadMain + simulated 48 kHz RT DAC + real 30 ms
  //    guest audio DPC stall mid-stream -> 0 underruns, 0 overruns, and automatic cushion recovery!
  {
    AuhalAudioConfig cfg{};
    cfg.headless_mode = true;
    cfg.enable_pump_thread = false;
    cfg.enable_xma_worker = false;
    cfg.requested_buffer_frames = 128U;
    cfg.force_stereo = true;
    cfg.respect_cvars = false;

    AuhalAudioSystem apu(cfg);
    REQUIRE(apu.Initialize(&mem));

    // Switch driver into simulated live-HW mode so XAudioBridge::PumpThreadMain exercises the exact
    // crystal-locked 48 kHz + feedback-paced cushion top-up path deterministically.
    apu.driver().ConfigureSimulatedHardwareForTest(/*live_hw_mode=*/true, /*initial_frames=*/128U);
    apu.xaudio_bridge().StartPumpThread();

    std::atomic<bool> stall_guest{false};
    std::atomic<bool> stop_dac{false};
    std::atomic<bool> stall_armed{false};
    std::atomic<bool> stall_completed{false};
    std::atomic<std::uint32_t> stall_callbacks_rendered{0U};
    std::atomic<std::uint32_t> deferred_dpcs{0U};
    std::uint32_t client_idx = 0xFFU;

    REQUIRE(apu.RegisterClient(
        [&](std::uint32_t) {
          if (stall_guest.load(std::memory_order_acquire)) {
            deferred_dpcs.fetch_add(1U, std::memory_order_acq_rel);
            return;
          }
          (void)apu.SubmitFrame(client_idx, samples_guest);
        },
        0U, &client_idx));

    // Simulate a 48 kHz CoreAudio RT render thread firing every 2.667 ms (128 frames).
    // Once armed at full steady-state cushion (6 frames), stall the guest for an exact 12-callback
    // (1,536 samples = 32.0 ms > 30 ms) window so the test is immune to OS sleep oversleep under
    // TSan while still exercising genuine real-time multi-threaded pacing.
    std::thread dac_thread([&]() {
      std::array<float, 128U * 2U> rt_out{};
      auto next_cb = std::chrono::steady_clock::now();
      while (!stop_dac.load(std::memory_order_acquire)) {
        const auto now = std::chrono::steady_clock::now();
        next_cb += std::chrono::microseconds(2667);
        if (next_cb < now) {
          next_cb = now + std::chrono::microseconds(2667);
        }
        std::this_thread::sleep_until(next_cb);

        if (stall_armed.load(std::memory_order_acquire) &&
            !stall_guest.load(std::memory_order_acquire) &&
            !stall_completed.load(std::memory_order_acquire) &&
            apu.ring_buffer().QueuedFrames() >= xello::apu::default_target_queued_frames) {
          stall_guest.store(true, std::memory_order_release);
        }

        apu.driver().RenderForTest(rt_out.data(), 128U);

        if (stall_guest.load(std::memory_order_acquire)) {
          const std::uint32_t cbs =
              stall_callbacks_rendered.fetch_add(1U, std::memory_order_acq_rel) + 1U;
          if (cbs >= 12U) {
            stall_guest.store(false, std::memory_order_release);
            stall_completed.store(true, std::memory_order_release);
            // Guest DPC thread wakes up and submits its first resumed frame before the next RT
            // callback, letting PumpThreadMain's feedback top-up refill the cushion smoothly.
            if (deferred_dpcs.exchange(0U, std::memory_order_acq_rel) > 0U) {
              (void)apu.SubmitFrame(client_idx, samples_guest);
            }
          }
        }
      }
    });

    // Wait for startup pre-roll + smooth feedback top-up to reach the 6-frame steady cushion.
    REQUIRE(WaitUntil(
        [&]() {
          return apu.ring_buffer().QueuedFrames() >= xello::apu::default_target_queued_frames &&
                 apu.driver().frames_rendered() >= 1024U;
        },
        std::chrono::milliseconds(1000)));
    CHECK(apu.ring_buffer().underruns() == 0U);
    CHECK(apu.ring_buffer().overruns() == 0U);

    // Arm and execute the full 12-callback (32.0 ms > 30 ms) mid-stream guest audio DPC stall!
    stall_armed.store(true, std::memory_order_release);
    REQUIRE(WaitUntil([&]() { return stall_completed.load(std::memory_order_acquire); },
                      std::chrono::milliseconds(1500)));
    CHECK(stall_callbacks_rendered.load(std::memory_order_acquire) == 12U);

    // Verify cushion smoothly recovers back toward steady-state target with 0 underruns!
    REQUIRE(WaitUntil(
        [&]() {
          return apu.ring_buffer().QueuedFrames() >=
                 (xello::apu::default_target_queued_frames - 1U);
        },
        std::chrono::milliseconds(1000)));
    CHECK(apu.ring_buffer().underruns() == 0U);
    CHECK(apu.ring_buffer().overruns() == 0U);
    const double ratio = apu.driver().last_resample_ratio();
    CHECK(ratio >= xello::apu::min_drift_resample_ratio);
    CHECK(ratio <= xello::apu::max_drift_resample_ratio);

    stop_dac.store(true, std::memory_order_release);
    dac_thread.join();
    REQUIRE(apu.UnregisterClient(client_idx));
    apu.Shutdown();
  }

  REQUIRE(mem.Deallocate(samples_guest));
}

TEST_CASE(
    "Sprint14: Short burst with client unregister or stopped submission drains smoothly without "
    "hanging",
    "[apu][auhal][sprint14]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  AuhalAudioConfig cfg{};
  cfg.headless_mode = true;
  cfg.enable_pump_thread = false;
  cfg.enable_xma_worker = false;
  cfg.requested_buffer_frames = 128U;
  cfg.force_stereo = true;
  cfg.respect_cvars = false;

  AuhalAudioSystem apu(cfg);
  REQUIRE(apu.Initialize(&mem));

  xello::apu::AudioFrame cue{};
  cue.samples.fill(0.4F);
  std::array<float, 128U * 2U> out{};

  // 1. Short 1-frame and 2-frame bursts followed immediately by UnregisterClient (< 4-frame
  //    pre-roll): MUST bypass pre-roll wait, output the queued signal, fade smoothly to silence,
  //    and record 0 underruns!
  for (const int burst_frames : {1, 2}) {
    std::uint32_t client_idx = 0xFFU;
    REQUIRE(apu.RegisterClient({}, 0U, &client_idx));
    for (int f = 0; f < burst_frames; ++f) {
      REQUIRE(apu.xaudio_bridge().SubmitHostFrame(cue));
    }
    REQUIRE(apu.UnregisterClient(client_idx));
    CHECK(apu.driver().IsIdleWhenEmpty());

    float max_peak = 0.0F;
    for (int cb = 0; cb < 12; ++cb) {
      apu.driver().RenderForTest(out.data(), 128U);
      for (const float s : out) {
        max_peak = std::max(max_peak, std::abs(s));
      }
    }
    CHECK(max_peak > 0.1F);
    CHECK(apu.ring_buffer().Empty());
    CHECK(apu.ring_buffer().underruns() == 0U);
    for (const float s : out) {
      CHECK(s == 0.0F);
    }
  }

  // 2. Short 2-frame cue where the client stays registered but stops submitting: pre-roll MUST
  //    release after the bounded grace window so short cues never hang indefinitely!
  std::uint32_t cue_client = 0xFFU;
  REQUIRE(apu.RegisterClient({}, 0U, &cue_client));
  REQUIRE(apu.xaudio_bridge().SubmitHostFrame(cue));
  REQUIRE(apu.xaudio_bridge().SubmitHostFrame(cue));

  // Initial callbacks inside the pre-roll grace window stay silent with 0 underruns.
  for (int cb = 0; cb < 4; ++cb) {
    out.fill(1.0F);
    apu.driver().RenderForTest(out.data(), 128U);
    for (const float s : out) {
      CHECK(s == 0.0F);
    }
  }
  CHECK(apu.ring_buffer().QueuedFrames() == 2U);
  CHECK(apu.ring_buffer().underruns() == 0U);

  // Continuing past the bounded grace window (<= 45 ms) releases and plays the queued frames!
  float cue_peak = 0.0F;
  for (int cb = 0; cb < 20; ++cb) {
    apu.driver().RenderForTest(out.data(), 128U);
    for (const float s : out) {
      cue_peak = std::max(cue_peak, std::abs(s));
    }
  }
  CHECK(cue_peak > 0.1F);
  CHECK(apu.ring_buffer().Empty());

  REQUIRE(apu.UnregisterClient(cue_client));
  apu.Shutdown();
}
