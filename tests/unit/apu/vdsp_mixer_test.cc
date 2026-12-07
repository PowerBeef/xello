// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/vdsp_mixer.h"

#include "xello/apu/auhal_driver.h"
#include "xello/apu/spsc_ring_buffer.h"
#include "xello/base/endian.h"

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <vector>

namespace {

thread_local bool g_alloc_trap_armed = false;
thread_local std::uint64_t g_alloc_trap_count = 0U;

class AllocationTrapScope {
 public:
  AllocationTrapScope() noexcept {
    g_alloc_trap_count = 0U;
    g_alloc_trap_armed = true;
  }
  ~AllocationTrapScope() noexcept { g_alloc_trap_armed = false; }

  AllocationTrapScope(const AllocationTrapScope&) = delete;
  AllocationTrapScope& operator=(const AllocationTrapScope&) = delete;

  [[nodiscard]] std::uint64_t allocations() const noexcept { return g_alloc_trap_count; }
};

void* AllocateChecked(std::size_t size, std::size_t alignment) noexcept {
  if (g_alloc_trap_armed) {
    ++g_alloc_trap_count;
  }
  const std::size_t alloc_size = (size == 0U) ? 1U : size;
  if (alignment <= alignof(std::max_align_t)) {
    return std::malloc(alloc_size);
  }
  void* ptr = nullptr;
  const std::size_t valid_align = std::max(alignment, sizeof(void*));
  if (posix_memalign(&ptr, valid_align, alloc_size) != 0) {
    return nullptr;
  }
  return ptr;
}

}  // namespace

// Global operator new/delete overrides instrumented with a thread-local trap to prove
// mathematically at runtime that VdspMixer::ProcessFrame and AuhalDriver::RenderForTest perform
// ZERO heap allocations on the real-time audio path.
void* operator new(std::size_t size) {
  void* ptr = AllocateChecked(size, alignof(std::max_align_t));
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  return AllocateChecked(size, alignof(std::max_align_t));
}

void* operator new(std::size_t size, std::align_val_t alignment) {
  void* ptr = AllocateChecked(size, static_cast<std::size_t>(alignment));
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void* operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept {
  return AllocateChecked(size, static_cast<std::size_t>(alignment));
}

void* operator new[](std::size_t size) {
  return ::operator new(size);
}

void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept {
  return ::operator new(size, tag);
}

void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}

void* operator new[](std::size_t size, std::align_val_t alignment,
                     const std::nothrow_t& tag) noexcept {
  return ::operator new(size, alignment, tag);
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::align_val_t) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
  std::free(ptr);
}

void operator delete[](void* ptr) noexcept {
  std::free(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept {
  std::free(ptr);
}

void operator delete[](void* ptr, std::align_val_t) noexcept {
  std::free(ptr);
}

void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
  std::free(ptr);
}

namespace {

using xello::apu::AudioFrame;
using xello::apu::AuhalDriver;
using xello::apu::AuhalDriverConfig;
using xello::apu::ChannelIndex;
using xello::apu::MixerConfig;
using xello::apu::SpscAudioRingBuffer;
using xello::apu::VdspMixer;

constexpr double sample_rate = 48000.0;
constexpr double two_pi = 2.0 * std::numbers::pi;

}  // namespace

TEST_CASE("VdspMixer ITU-R BS.775 5.1 -> stereo downmix, guest conversions, and vDSP_desamp",
          "[apu][vdsp]") {
  VdspMixer mixer;

  // 1. ITU-R BS.775-3 exact matrix check: L = FL + 0.7071*C + 0.7071*BL, R = FR + 0.7071*C +
  // 0.7071*BR.
  AudioFrame frame{};
  for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
    const double phase = two_pi * 1000.0 * static_cast<double>(i) / sample_rate;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kFrontLeft))[i] =
        0.4F * static_cast<float>(std::sin(phase));
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kFrontRight))[i] =
        0.3F * static_cast<float>(std::cos(phase));
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kCenter))[i] =
        0.2F * static_cast<float>(std::sin(phase));
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kLfe))[i] = 0.5F;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kBackLeft))[i] =
        0.15F * static_cast<float>(std::sin(phase));
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kBackRight))[i] =
        0.15F * static_cast<float>(std::cos(phase));
  }

  std::array<float, xello::apu::xaudio_frame_samples * 2U> stereo_out{};
  MixerConfig cfg{};
  cfg.force_stereo = true;
  cfg.output_channels = 2U;

  const std::uint32_t written =
      mixer.ProcessFrame(frame, stereo_out.data(), xello::apu::xaudio_frame_samples, cfg, 1.0);
  REQUIRE(written == xello::apu::xaudio_frame_samples);

  constexpr float inv_sqrt2 = 0.7071067811865475F;
  constexpr float norm_no_lfe = VdspMixer::DownmixNormGain(0.0F);
  double sig_power = 0.0;
  double err_power = 0.0;
  for (std::uint32_t i = 0U; i < written; ++i) {
    const double phase = two_pi * 1000.0 * static_cast<double>(i) / sample_rate;
    const float ref_l = norm_no_lfe * (0.4F + (inv_sqrt2 * 0.2F) + (inv_sqrt2 * 0.15F)) *
                        static_cast<float>(std::sin(phase));
    const float ref_r = norm_no_lfe * ((0.3F * static_cast<float>(std::cos(phase))) +
                                       (inv_sqrt2 * 0.2F * static_cast<float>(std::sin(phase))) +
                                       (inv_sqrt2 * 0.15F * static_cast<float>(std::cos(phase))));
    const double el = static_cast<double>(stereo_out[i * 2U]) - ref_l;
    const double er = static_cast<double>(stereo_out[(i * 2U) + 1U]) - ref_r;
    sig_power += (static_cast<double>(ref_l) * ref_l) + (static_cast<double>(ref_r) * ref_r);
    err_power += (el * el) + (er * er);
  }
  const double snr_db = (err_power > 0.0) ? (10.0 * std::log10(sig_power / err_power)) : 140.0;
  CHECK(snr_db > 100.0);

  // Full-scale 5.1 input downmixed to 2.0 MUST stay <= 1.0 without hard-clipping distortion.
  AudioFrame full_scale{};
  for (std::uint32_t ch = 0U; ch < xello::apu::xaudio_channels; ++ch) {
    for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
      full_scale.ChannelData(ch)[i] = 1.0F;
    }
  }
  std::array<float, xello::apu::xaudio_frame_samples * 2U> full_stereo{};
  REQUIRE(mixer.ProcessFrame(full_scale, full_stereo.data(), xello::apu::xaudio_frame_samples, cfg,
                             1.0) == xello::apu::xaudio_frame_samples);
  CHECK(full_stereo[0U] == Catch::Approx(1.0F).margin(1e-4F));
  CHECK(full_stereo[1U] == Catch::Approx(1.0F).margin(1e-4F));

  // 2. Optional LFE fold-in + master_gain + mute + 5.1 passthrough + clipping.
  cfg.lfe_downmix_gain = 0.25F;
  cfg.master_gain = 0.5F;
  REQUIRE(mixer.ProcessFrame(frame, stereo_out.data(), xello::apu::xaudio_frame_samples, cfg,
                             1.0) == xello::apu::xaudio_frame_samples);
  CHECK(stereo_out[0U] ==
        Catch::Approx(0.5F * VdspMixer::DownmixNormGain(0.25F) * (0.25F * 0.5F)).margin(1e-4F));

  cfg.mute = true;
  REQUIRE(mixer.ProcessFrame(frame, stereo_out.data(), xello::apu::xaudio_frame_samples, cfg,
                             1.0) == xello::apu::xaudio_frame_samples);
  CHECK(stereo_out[0U] == 0.0F);
  CHECK(stereo_out[1U] == 0.0F);

  std::array<float, xello::apu::xaudio_frame_samples * 6U> surround_out{};
  MixerConfig cfg51{};
  cfg51.force_stereo = false;
  cfg51.output_channels = 6U;
  REQUIRE(mixer.ProcessFrame(frame, surround_out.data(), xello::apu::xaudio_frame_samples, cfg51,
                             1.0) == xello::apu::xaudio_frame_samples);
  CHECK(surround_out[3U] == Catch::Approx(0.5F));  // LFE preserved on channel 3.

  // 3. Guest big-endian planar float32 (including NaN sanitization) & interleaved float32.
  std::array<std::uint8_t, xello::apu::xaudio_frame_bytes> guest_be{};
  for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_floats; ++i) {
    const float v = (i == 0U) ? std::numeric_limits<float>::quiet_NaN() : 0.25F;
    xello::base::StoreBigEndian<float>(guest_be.data() + (i * sizeof(float)), v);
  }
  AudioFrame decoded_planar{};
  VdspMixer::ConvertGuestBigEndianFloatPlanar(guest_be, &decoded_planar);
  CHECK(decoded_planar.samples[0U] == 0.0F);  // NaN sanitized cleanly.
  CHECK(decoded_planar.samples[1U] == Catch::Approx(0.25F));

  AudioFrame decoded_interleaved{};
  VdspMixer::ConvertGuestBigEndianFloatInterleaved(guest_be, &decoded_interleaved);
  CHECK(decoded_interleaved.ChannelData(0U)[0U] == 0.0F);
  CHECK(decoded_interleaved.ChannelData(1U)[0U] == Catch::Approx(0.25F));

  // 4. Guest big-endian PCM16 conversion via vDSP_vflt16 + vDSP_vsmul.
  std::array<std::uint8_t, 64U * 2U> pcm16_mono_be{};
  for (std::uint32_t i = 0U; i < 64U; ++i) {
    xello::base::StoreBigEndian<std::int16_t>(pcm16_mono_be.data() + (i * 2U), 16384);
  }
  AudioFrame decoded_pcm{};
  mixer.ConvertGuestBigEndianPcm16(pcm16_mono_be, 64U, 1U, &decoded_pcm);
  CHECK(decoded_pcm.ChannelData(0U)[0U] == Catch::Approx(0.5F).margin(1e-4F));
  CHECK(decoded_pcm.ChannelData(1U)[0U] == Catch::Approx(0.5F).margin(1e-4F));  // Mono duplicated.

  // 5. AccumulateFrame clipping check.
  AudioFrame accum_a{};
  AudioFrame accum_b{};
  accum_a.samples.fill(0.75F);
  accum_b.samples.fill(0.75F);
  VdspMixer::AccumulateFrame(accum_a, &accum_b);
  CHECK(accum_b.samples[0U] == Catch::Approx(1.0F));

  // 6. Anti-aliased vDSP_desamp decimation check (2x decimation of DC & low-freq signal).
  std::array<float, 64> dc_in{};
  dc_in.fill(0.6F);
  std::array<float, 32> dc_out{};
  const std::uint32_t dec_count = mixer.DecimateWithFilter(dc_in, 2U, dc_out);
  REQUIRE(dec_count > 20U);
  CHECK(dc_out[4U] == Catch::Approx(0.6F).margin(1e-5F));
  CHECK(mixer.DecimateWithFilter(dc_in, 0U, dc_out) == 0U);
  CHECK(mixer.DecimateWithFilter(dc_in, 2U, {}) == 0U);

  // 7. Defensive null/short-buffer, 5.1 gain scaling, SetRatioForTesting, and reservoir overflow.
  VdspMixer::ConvertGuestBigEndianFloatPlanar(guest_be, nullptr);
  VdspMixer::ConvertGuestBigEndianFloatPlanar(std::span<const std::uint8_t>(guest_be.data(), 16U),
                                              &decoded_planar);
  CHECK(decoded_planar.samples[0U] == 0.0F);
  VdspMixer::ConvertGuestBigEndianFloatInterleaved(guest_be, nullptr);
  VdspMixer::ConvertGuestBigEndianFloatInterleaved(
      std::span<const std::uint8_t>(guest_be.data(), 16U), &decoded_interleaved);
  CHECK(decoded_interleaved.samples[0U] == 0.0F);
  mixer.ConvertGuestBigEndianPcm16(pcm16_mono_be, 64U, 1U, nullptr);
  mixer.ConvertGuestBigEndianPcm16(pcm16_mono_be, 0U, 1U, &decoded_pcm);
  mixer.ConvertGuestBigEndianPcm16(std::span<const std::uint8_t>(pcm16_mono_be.data(), 4U), 64U, 1U,
                                   &decoded_pcm);
  VdspMixer::AccumulateFrame(accum_a, nullptr);

  cfg51.master_gain = 0.5F;
  REQUIRE(mixer.ProcessFrame(frame, surround_out.data(), xello::apu::xaudio_frame_samples, cfg51,
                             1.0) == xello::apu::xaudio_frame_samples);
  CHECK(surround_out[3U] == Catch::Approx(0.25F));
  CHECK(mixer.ProcessFrame(frame, nullptr, 256U, cfg51, 1.0) == 0U);
  CHECK(mixer.ProcessFrame(frame, surround_out.data(), 0U, cfg51, 1.0) == 0U);

  mixer.SetRatioForTesting(1.002);
  CHECK(mixer.current_ratio() == Catch::Approx(1.002));
  CHECK(mixer.RequiredInputFramesFor(0U, 1.0) == 0U);
  mixer.RenderFromReservoir(nullptr, 128U, cfg, 1.0);
  // Empty reservoir zero-pads cleanly.
  std::array<float, 64U * 2U> empty_res_out{};
  empty_res_out.fill(9.0F);
  mixer.RenderFromReservoir(empty_res_out.data(), 64U, cfg, 1.0);
  CHECK(empty_res_out[0U] == 0.0F);
  // Saturating the streaming reservoir (> 8 x 256 frames) cleanly drops oldest samples.
  for (int i = 0; i < 10; ++i) {
    mixer.PushReservoirFrame(frame);
  }
  CHECK(mixer.ReservoirAvailableFrames() <= xello::apu::mixer_reservoir_capacity);
}

TEST_CASE("VdspMixer drift micro-resampler achieves > 60 dB SNR and low THD on 1 kHz sine",
          "[apu][vdsp]") {
  for (const double ratio : {0.996, 1.003}) {
    VdspMixer mixer;
    MixerConfig cfg{};
    cfg.force_stereo = true;
    cfg.output_channels = 2U;

    constexpr double freq_hz = 1000.0;
    constexpr double amp = 0.8;
    constexpr std::uint32_t num_frames = 20U;

    std::vector<float> out_left;
    out_left.reserve(num_frames * 260U);

    std::array<float, 270U * 2U> block_out{};
    for (std::uint32_t f = 0U; f < num_frames; ++f) {
      AudioFrame frame{};
      const std::uint32_t base_sample = f * xello::apu::xaudio_frame_samples;
      for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
        const auto t = static_cast<double>(base_sample + i);
        const auto s = static_cast<float>(amp * std::sin(two_pi * freq_hz * t / sample_rate));
        frame.ChannelData(0U)[i] = s;
        frame.ChannelData(1U)[i] = s;
      }

      const std::uint32_t produced = mixer.ProcessFrame(frame, block_out.data(), 270U, cfg, ratio);
      REQUIRE(produced >= 254U);
      REQUIRE(produced <= 258U);
      for (std::uint32_t i = 0U; i < produced; ++i) {
        out_left.push_back(block_out[i * 2U]);
      }
    }

    // Compare steady-state samples against exact analytic sine at resampled phase.
    // Note: cubic Hermite starts with phase = 1.0 over [h0, h1, h2, x0, ...], which has
    // an exact -2.0-sample reference offset relative to x0.
    constexpr std::size_t skip = 16U;
    REQUIRE(out_left.size() > 2048U);
    const std::size_t n = out_left.size() - skip - 16U;

    double sig_pow = 0.0;
    double err_pow = 0.0;
    for (std::size_t k = 0U; k < n; ++k) {
      const std::size_t idx = skip + k;
      const double src_pos = (static_cast<double>(idx) * ratio) - 2.0;
      const double ref = amp * static_cast<double>(VdspMixer::DownmixNormGain(0.0F)) *
                         std::sin(two_pi * freq_hz * src_pos / sample_rate);
      const double diff = static_cast<double>(out_left[idx]) - ref;
      sig_pow += ref * ref;
      err_pow += diff * diff;
    }

    const double snr_db = 10.0 * std::log10(sig_pow / std::max(err_pow, 1e-18));
    INFO("Drift ratio=" << ratio << " measured SNR=" << snr_db << " dB");
    CHECK(snr_db > 60.0);

    // Measure THD via DFT at fundamental f0 = freq_hz * ratio and harmonics 2*f0..5*f0.
    const auto dft_mag_sq = [&](int harmonic) -> double {
      double re = 0.0;
      double im = 0.0;
      const double omega = two_pi * (freq_hz * ratio * static_cast<double>(harmonic)) / sample_rate;
      for (std::size_t k = 0U; k < n; ++k) {
        // Hann window suppresses spectral leakage for non-integer cycles.
        const double w =
            0.5 * (1.0 - std::cos(two_pi * static_cast<double>(k) / static_cast<double>(n - 1U)));
        const double sample = static_cast<double>(out_left[skip + k]) * w;
        re += sample * std::cos(omega * static_cast<double>(k));
        im -= sample * std::sin(omega * static_cast<double>(k));
      }
      return (re * re) + (im * im);
    };

    const double fund_sq = dft_mag_sq(1);
    double harm_sq = 0.0;
    for (int h = 2; h <= 5; ++h) {
      harm_sq += dft_mag_sq(h);
    }
    const double thd_pct = 100.0 * std::sqrt(harm_sq / std::max(fund_sq, 1e-18));
    INFO("Drift ratio=" << ratio << " measured THD=" << thd_pct << "%");
    CHECK(thd_pct < 0.1);
  }

  // Verify drift ratio controller stays strictly within [0.995, 1.005] and locks to the scaled
  // steady-state target depth across low-latency (cap 2/4/8) and default (cap 12) capacities.
  for (const auto [cap, expected_target] : std::array<std::pair<std::uint32_t, std::uint32_t>, 4>{
           {{2U, 1U}, {4U, 2U}, {8U, 4U}, {12U, 6U}}}) {
    VdspMixer ctrl;
    CHECK(ctrl.UpdateDriftRatio(expected_target, cap) == Catch::Approx(1.0));
    CHECK(ctrl.UpdateDriftRatio(expected_target + 1U, cap) > 1.0);
    for (int i = 0; i < 100; ++i) {
      const double r_high = ctrl.UpdateDriftRatio(cap, cap);
      CHECK(r_high >= xello::apu::min_drift_resample_ratio);
      CHECK(r_high <= xello::apu::max_drift_resample_ratio);
    }
    CHECK(ctrl.current_ratio() > 1.0);
    for (int i = 0; i < 100; ++i) {
      const double r_low = ctrl.UpdateDriftRatio(0U, cap);
      CHECK(r_low >= xello::apu::min_drift_resample_ratio);
      CHECK(r_low <= xello::apu::max_drift_resample_ratio);
    }
    CHECK(ctrl.current_ratio() < 1.0);
  }
}

TEST_CASE(
    "Zero heap allocations verified inside VdspMixer::ProcessFrame and AuhalDriver::RenderForTest",
    "[apu][vdsp][rt]") {
  // Sanity-check that our global operator new trap actually catches allocations!
  // Calling ::operator new directly + compiler barrier prevents C++ [expr.new] elision
  // under -O2 (Profile) and -O3 -flto=thin (Release).
  std::uint64_t sanity_allocs = 0U;
  {
    AllocationTrapScope trap;
    void* probe = ::operator new(sizeof(std::uint64_t));
    asm volatile("" : "+r"(probe) : : "memory");
    sanity_allocs = trap.allocations();
    ::operator delete(probe);
  }
  REQUIRE(sanity_allocs >= 1U);

  // 1. Prove VdspMixer::ProcessFrame performs ZERO heap allocations across stereo, 5.1, & drift.
  VdspMixer mixer;
  AudioFrame frame{};
  for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
    frame.ChannelData(0U)[i] = 0.5F * std::sin(0.1F * static_cast<float>(i));
    frame.ChannelData(1U)[i] = 0.5F * std::cos(0.1F * static_cast<float>(i));
    frame.ChannelData(2U)[i] = 0.25F;
  }
  std::array<float, 270U * 6U> out_buf{};
  MixerConfig stereo_cfg{.force_stereo = true, .output_channels = 2U};
  MixerConfig surround_cfg{.force_stereo = false, .output_channels = 6U};

  std::uint64_t mixer_allocs = 0U;
  {
    AllocationTrapScope trap;
    for (int i = 0; i < 32; ++i) {
      (void)mixer.ProcessFrame(frame, out_buf.data(), 270U, stereo_cfg, 1.002);
      (void)mixer.ProcessFrame(frame, out_buf.data(), 270U, surround_cfg, 0.998);
    }
    mixer_allocs = trap.allocations();
  }
  CHECK(mixer_allocs == 0U);

  // 2. Prove AuhalDriver::RenderForTest (exact CoreAudio IOProc RT callback body) performs
  // ZERO heap allocations across normal playback, variable frame sizes, AND underrun fade-outs!
  SpscAudioRingBuffer ring(4U);
  AuhalDriver driver(&ring);
  AuhalDriverConfig drv_cfg{};
  drv_cfg.force_stereo = true;
  drv_cfg.requested_buffer_frames = 128U;
  REQUIRE(driver.StartHeadless(drv_cfg));

  for (int i = 0; i < 4; ++i) {
    REQUIRE(ring.TryPush(frame));
  }

  std::array<float, 512U * 2U> rt_out{};
  std::uint64_t rt_allocs = 0U;
  {
    AllocationTrapScope trap;
    driver.RenderForTest(rt_out.data(), 128U);
    driver.RenderForTest(rt_out.data(), 256U);
    driver.RenderForTest(rt_out.data(), 512U);  // Drains remaining frames + triggers underrun fade!
    driver.RenderForTest(rt_out.data(), 128U);  // Pure silence underrun!
    rt_allocs = trap.allocations();
  }
  CHECK(rt_allocs == 0U);
  CHECK(driver.frames_rendered() == 1024U);
  CHECK(driver.render_callbacks() == 4U);
  driver.Stop();

  // 3. Prove startup pre-roll silence, active release, 32 ms stall absorption, and idle fade-out
  //    reset perform ZERO heap allocations on the RT callback thread!
  SpscAudioRingBuffer preroll_ring(12U);
  AuhalDriver preroll_driver(&preroll_ring);
  AuhalDriverConfig pr_cfg{};
  pr_cfg.force_stereo = true;
  pr_cfg.requested_buffer_frames = 128U;
  pr_cfg.startup_preroll_frames = xello::apu::auto_startup_preroll_frames;
  REQUIRE(preroll_driver.StartHeadless(pr_cfg));
  preroll_driver.SetIdleWhenEmpty(false);

  std::uint64_t preroll_rt_allocs = 0U;
  {
    AllocationTrapScope trap;
    REQUIRE(preroll_ring.TryPush(frame));
    preroll_driver.RenderForTest(rt_out.data(), 256U);  // Pre-roll silence (queued=1 < 4)
    for (int i = 0; i < 6; ++i) {
      REQUIRE(preroll_ring.TryPush(frame));
    }
    preroll_driver.RenderForTest(rt_out.data(), 128U);  // Pre-roll release (queued=7 >= 4)
    // Absorb a full 32 ms stall (12 x 128 = 1,536 samples) with 0 pushes and 0 underruns!
    for (int i = 0; i < 12; ++i) {
      preroll_driver.RenderForTest(rt_out.data(), 128U);
    }
    preroll_driver.SetIdleWhenEmpty(true);
    for (int i = 0; i < 8; ++i) {
      preroll_driver.RenderForTest(rt_out.data(), 256U);  // Drain + fade-out + idle reset
    }
    preroll_rt_allocs = trap.allocations();
  }
  CHECK(preroll_rt_allocs == 0U);
  CHECK(preroll_ring.underruns() == 0U);
  preroll_driver.Stop();
}

TEST_CASE("VdspMixer unity-to-fractional transition continuity and empty-reservoir phase safety",
          "[apu][vdsp][sprint8]") {
  constexpr double two_pi = 2.0 * std::numbers::pi;
  constexpr double sample_rate = 48000.0;
  constexpr double freq_hz = 1000.0;
  constexpr double amp = 0.7;

  SECTION("Unity -> fractional ratio transition produces zero click at block boundary") {
    VdspMixer mixer;
    MixerConfig cfg{};
    cfg.force_stereo = true;
    cfg.output_channels = 2U;

    std::vector<float> out_left;
    std::size_t boundary_index = 0U;
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      AudioFrame frame{};
      for (std::uint32_t s = 0U; s < xello::apu::xaudio_frame_samples; ++s) {
        const std::uint32_t g = (f * xello::apu::xaudio_frame_samples) + s;
        frame.ChannelData(0U)[s] = static_cast<float>(
            amp * std::sin(two_pi * freq_hz * static_cast<double>(g) / sample_rate));
      }
      const double ratio = (f == 0U) ? 1.0 : 1.003;
      std::array<float, 270U * 2U> block{};
      const std::uint32_t produced = mixer.ProcessFrame(frame, block.data(), 270U, cfg, ratio);
      REQUIRE(produced >= 250U);
      if (f == 1U) {
        boundary_index = out_left.size();
      }
      for (std::uint32_t i = 0U; i < produced; ++i) {
        out_left.push_back(block[i * 2U]);
      }
    }

    REQUIRE(boundary_index == xello::apu::xaudio_frame_samples);
    const double max_natural_step = amp * (two_pi * freq_hz * 1.005 / sample_rate);
    // Check sample-to-sample continuity directly across the unity -> 1.003 boundary and all frames.
    for (std::size_t i = 1U; i < out_left.size(); ++i) {
      const double delta =
          std::abs(static_cast<double>(out_left[i]) - static_cast<double>(out_left[i - 1U]));
      CHECK(delta <= max_natural_step + 0.015);
    }
    const double boundary_delta = std::abs(static_cast<double>(out_left[boundary_index]) -
                                           static_cast<double>(out_left[boundary_index - 1U]));
    INFO("Unity->1.003 boundary delta=" << boundary_delta << " natural_max=" << max_natural_step);
    CHECK(boundary_delta <= max_natural_step + 0.01);
  }

  SECTION("Empty reservoir renders silence without phase runaway on recovery") {
    VdspMixer mixer;
    MixerConfig cfg{};
    cfg.force_stereo = true;
    cfg.output_channels = 2U;

    // Render 4 blocks while reservoir is completely empty.
    std::array<float, 256U * 2U> out{};
    for (int i = 0; i < 4; ++i) {
      out.fill(1.0F);
      mixer.RenderFromReservoir(out.data(), 256U, cfg, 1.004);
      for (const float v : out) {
        CHECK(v == 0.0F);
      }
    }

    // Push two live frames: audio MUST recover immediately with full amplitude (no phase skip!).
    AudioFrame live{};
    for (std::uint32_t s = 0U; s < xello::apu::xaudio_frame_samples; ++s) {
      live.ChannelData(0U)[s] = 0.6F;
      live.ChannelData(1U)[s] = -0.4F;
    }
    mixer.PushReservoirFrame(live);
    mixer.PushReservoirFrame(live);
    mixer.RenderFromReservoir(out.data(), 256U, cfg, 1.0);

    // Steady-state samples (after 2-sample history warm-up) must match exact live signal
    // scaled by the normalized 5.1 -> 2.0 ITU-R BS.775-3 downmix gain.
    constexpr float norm_gain = VdspMixer::DownmixNormGain(0.0F);
    for (std::uint32_t i = 4U; i < 250U; ++i) {
      CHECK(out[i * 2U] == Catch::Approx(0.6F * norm_gain).margin(0.01F));
      CHECK(out[(i * 2U) + 1U] == Catch::Approx(-0.4F * norm_gain).margin(0.01F));
    }
  }
}

TEST_CASE(
    "MultiRateResampler 22.05/24/32/44.1/48 kHz + drift, transitions, loop wrap, and 0 allocs",
    "[apu][vdsp][multirate][rt][sprint8]") {
  using xello::apu::MultiRateConfig;
  using xello::apu::MultiRateResampler;

  constexpr double two_pi = 2.0 * std::numbers::pi;
  constexpr double target_rate = 48000.0;
  constexpr double freq_hz = 1000.0;
  constexpr double amp = 0.75;

  SECTION("All 5 Xbox 360 sample rates + crystal drift achieve high SNR and low THD") {
    constexpr std::array<std::uint32_t, 5> rates = {22050U, 24000U, 32000U, 44100U, 48000U};
    constexpr std::array<double, 3> drifts = {0.996, 1.0, 1.004};

    for (const std::uint32_t src_rate : rates) {
      for (const double drift : drifts) {
        MultiRateConfig cfg{};
        cfg.source_rate_hz = src_rate;
        cfg.target_rate_hz = 48000U;
        cfg.channels = 2U;
        cfg.drift_ratio = drift;
        MultiRateResampler rs(cfg);

        const double step = (static_cast<double>(src_rate) / target_rate) * drift;
        std::vector<float> out_l;
        std::vector<float> out_r;
        std::array<float, 256U> in_l{};
        std::array<float, 256U> in_r{};
        std::array<float, 1024U> blk_l{};
        std::array<float, 1024U> blk_r{};

        std::uint64_t src_cursor = 0U;
        for (int b = 0; b < 14; ++b) {
          for (std::uint32_t s = 0U; s < 256U; ++s) {
            const double t = static_cast<double>(src_cursor + s) / static_cast<double>(src_rate);
            in_l[s] = static_cast<float>(amp * std::sin(two_pi * freq_hz * t));
            in_r[s] = static_cast<float>(amp * std::cos(two_pi * freq_hz * t));
          }
          src_cursor += 256U;
          const std::array<const float*, 2> in_ptrs = {in_l.data(), in_r.data()};
          REQUIRE(rs.PushPlanar(in_ptrs.data(), 2U, 256U) == 256U);

          const std::array<float*, 2> out_ptrs = {blk_l.data(), blk_r.data()};
          const std::uint32_t got = rs.ProcessPlanar(out_ptrs.data(), 2U, 1024U);
          out_l.insert(out_l.end(), blk_l.begin(),
                       blk_l.begin() + static_cast<std::ptrdiff_t>(got));
          out_r.insert(out_r.end(), blk_r.begin(),
                       blk_r.begin() + static_cast<std::ptrdiff_t>(got));
        }

        REQUIRE(out_l.size() > 2048U);
        constexpr std::size_t skip = 24U;
        const std::size_t n = out_l.size() - skip - 24U;

        double sig_pow = 0.0;
        double err_pow = 0.0;
        for (std::size_t k = 0U; k < n; ++k) {
          const std::size_t idx = skip + k;
          const double src_pos = static_cast<double>(idx) * step;
          const double ref =
              amp * std::sin(two_pi * freq_hz * src_pos / static_cast<double>(src_rate));
          const double diff = static_cast<double>(out_l[idx]) - ref;
          sig_pow += ref * ref;
          err_pow += diff * diff;
        }
        const double snr_db = 10.0 * std::log10(sig_pow / std::max(err_pow, 1e-18));
        INFO("rate=" << src_rate << " drift=" << drift << " SNR=" << snr_db << " dB");
        CHECK(snr_db > 65.0);

        // Bit-exact check on 48 kHz unity passthrough.
        if (src_rate == 48000U && drift == 1.0) {
          CHECK(snr_db > 120.0);
        }

        // Verify THD < 0.05%.
        const auto dft_mag_sq = [&](int harmonic) -> double {
          double re = 0.0;
          double im = 0.0;
          const double omega =
              two_pi * (freq_hz * drift * static_cast<double>(harmonic)) / target_rate;
          for (std::size_t k = 0U; k < n; ++k) {
            const double w =
                0.5 *
                (1.0 - std::cos(two_pi * static_cast<double>(k) / static_cast<double>(n - 1U)));
            const double sample = static_cast<double>(out_l[skip + k]) * w;
            re += sample * std::cos(omega * static_cast<double>(k));
            im -= sample * std::sin(omega * static_cast<double>(k));
          }
          return (re * re) + (im * im);
        };
        const double fund_sq = dft_mag_sq(1);
        double harm_sq = 0.0;
        for (int h = 2; h <= 5; ++h) {
          harm_sq += dft_mag_sq(h);
        }
        const double thd_pct = 100.0 * std::sqrt(harm_sq / std::max(fund_sq, 1e-18));
        INFO("rate=" << src_rate << " drift=" << drift << " THD=" << thd_pct << "%");
        CHECK(thd_pct < 0.05);
      }
    }
  }

  SECTION("Mid-stream rate transitions and pitched loop wraps produce zero clicks/pops") {
    MultiRateConfig cfg{};
    cfg.source_rate_hz = 22050U;
    cfg.target_rate_hz = 48000U;
    cfg.channels = 2U;
    MultiRateResampler rs(cfg);

    // Build an exact single-period 441-sample loop at 44.1 kHz (100 Hz integer period -> seamless
    // loop wrap) and feed in 128-sample XMA2 PCM16 subframes while sweeping rates & pitch!
    constexpr std::uint32_t loop_len = 441U;
    std::array<std::int16_t, 128U * 2U> pcm_subframe{};
    std::vector<float> mixed_l;
    std::uint32_t loop_cursor = 0U;

    constexpr std::array<std::uint32_t, 5> schedule_rates = {22050U, 48000U, 24000U, 44100U,
                                                             32000U};
    constexpr std::array<double, 5> schedule_pitches = {1.0, 1.5, 2.0, 0.75, 1.25};

    for (int quantum = 0; quantum < 50; ++quantum) {
      if ((quantum % 10) == 0) {
        const auto idx = static_cast<std::size_t>(quantum / 10);
        rs.SetSourceRateHz(schedule_rates[idx]);
        rs.SetPitchRatio(schedule_pitches[idx]);
      }

      // Refill input in 128-sample PCM16 subframes whenever needed.
      while (rs.AvailableInputFrames() < 640U) {
        for (std::uint32_t s = 0U; s < 128U; ++s) {
          const double angle =
              two_pi * static_cast<double>(loop_cursor) / static_cast<double>(loop_len);
          const auto sample = static_cast<std::int16_t>(
              std::lrintf(0.6F * 32767.0F * static_cast<float>(std::sin(angle))));
          pcm_subframe[s * 2U] = sample;
          pcm_subframe[(s * 2U) + 1U] = sample;
          loop_cursor = (loop_cursor + 1U) % loop_len;
        }
        REQUIRE(rs.PushInterleavedPcm16(pcm_subframe.data(), 2U, 128U) == 128U);
      }

      AudioFrame frame{};
      const std::uint32_t produced =
          rs.MixIntoFrame(&frame, 1.0F, xello::apu::xaudio_frame_samples, true);
      REQUIRE(produced == xello::apu::xaudio_frame_samples);
      for (std::uint32_t s = 0U; s < produced; ++s) {
        REQUIRE(std::isfinite(frame.ChannelData(0U)[s]));
        mixed_l.push_back(frame.ChannelData(0U)[s]);
      }
    }

    // Verify smooth waveform with zero clicks/pops across all rate switches and >30 loop wraps.
    // Max possible step of 0.6 * sin(2*pi*n/441) at max step=2.0 is 0.6 * (2*pi/441) * 2.0 =
    // 0.0171.
    double max_delta = 0.0;
    for (std::size_t i = 1U; i < mixed_l.size(); ++i) {
      const double delta =
          std::abs(static_cast<double>(mixed_l[i]) - static_cast<double>(mixed_l[i - 1U]));
      max_delta = std::max(max_delta, delta);
    }
    INFO("Max sample-to-sample delta across rate transitions + loop wraps=" << max_delta);
    CHECK(max_delta < 0.035);
  }

  SECTION("MultiRateResampler performs ZERO heap allocations on RT paths") {
    MultiRateConfig cfg{};
    cfg.source_rate_hz = 44100U;
    cfg.target_rate_hz = 48000U;
    cfg.channels = 2U;
    MultiRateResampler rs(cfg);

    std::array<float, 256U> in_l{};
    std::array<float, 256U> in_r{};
    std::array<std::int16_t, 128U * 2U> pcm{};
    std::array<float, 256U> out_l{};
    std::array<float, 256U> out_r{};
    in_l.fill(0.25F);
    in_r.fill(-0.25F);
    pcm.fill(4096);

    const std::array<const float*, 2> in_ptrs = {in_l.data(), in_r.data()};
    const std::array<float*, 2> out_ptrs = {out_l.data(), out_r.data()};
    AudioFrame mix_frame{};

    std::uint64_t allocs = 0U;
    {
      AllocationTrapScope trap;
      for (int i = 0; i < 16; ++i) {
        (void)rs.PushPlanar(in_ptrs.data(), 2U, 256U);
        (void)rs.PushInterleavedPcm16(pcm.data(), 2U, 128U);
        (void)rs.ProcessPlanar(out_ptrs.data(), 2U, 256U);
        (void)rs.MixIntoFrame(&mix_frame, 0.5F, xello::apu::xaudio_frame_samples, true);
      }
      allocs = trap.allocations();
    }
    CHECK(allocs == 0U);
  }
}

TEST_CASE(
    "Sprint11: Full 5-rate (22.05/24/32/44.1/48 kHz) vDSP resampling SNR, asymmetric boundary "
    "continuity, C0 downsampling handoff, and zero-alloc verification",
    "[apu][vdsp][multirate][rt][sprint11]") {
  using xello::apu::MultiRateConfig;
  using xello::apu::MultiRateResampler;

  constexpr std::array<std::uint32_t, 5> xbox_rates = {22050U, 24000U, 32000U, 44100U, 48000U};
  constexpr double target_rate = 48000.0;
  constexpr double amp = 0.72;

  SECTION(
      "All 5 Xbox 360 rates via strided PCM16 and asymmetric chunks have >65 dB SNR & 0 clicks") {
    constexpr std::array<std::uint32_t, 4> in_chunk_sizes = {37U, 128U, 193U, 256U};
    constexpr std::array<std::uint32_t, 3> out_chunk_sizes = {128U, 256U, 333U};

    for (const std::uint32_t src_rate : xbox_rates) {
      for (const std::uint32_t ch : {1U, 2U}) {
        MultiRateConfig cfg{};
        cfg.source_rate_hz = src_rate;
        cfg.target_rate_hz = xello::apu::xaudio_sample_rate_hz;
        cfg.channels = ch;
        MultiRateResampler rs(cfg);

        const double freq_hz = (src_rate <= 24000U) ? 1000.0 : 2500.0;
        const double step = static_cast<double>(src_rate) / target_rate;

        std::vector<float> out_l;
        std::vector<float> out_r;
        std::vector<std::size_t> boundary_indices;
        std::array<std::int16_t, 256U * 2U> pcm_in{};
        std::array<float, 333U> blk_l{};
        std::array<float, 333U> blk_r{};

        std::uint64_t src_cursor = 0U;
        for (std::size_t iter = 0U; iter < 40U; ++iter) {
          const std::uint32_t in_n = in_chunk_sizes[iter % in_chunk_sizes.size()];
          const std::uint32_t out_want = out_chunk_sizes[iter % out_chunk_sizes.size()];

          for (std::uint32_t s = 0U; s < in_n; ++s) {
            const double t = static_cast<double>(src_cursor + s) / static_cast<double>(src_rate);
            const auto sl = static_cast<std::int16_t>(
                std::lrintf(static_cast<float>(amp * 32767.0 * std::sin(two_pi * freq_hz * t))));
            const auto sr = static_cast<std::int16_t>(
                std::lrintf(static_cast<float>(amp * 32767.0 * std::cos(two_pi * freq_hz * t))));
            if (ch == 2U) {
              pcm_in[s * 2U] = sl;
              pcm_in[(s * 2U) + 1U] = sr;
            } else {
              pcm_in[s] = sl;
            }
          }
          src_cursor += in_n;
          REQUIRE(rs.PushInterleavedPcm16(pcm_in.data(), ch, in_n) == in_n);

          std::array<float*, 2> out_ptrs = {blk_l.data(), blk_r.data()};
          const std::uint32_t got = rs.ProcessPlanar(out_ptrs.data(), ch, out_want);
          if (got > 0U && !out_l.empty()) {
            boundary_indices.push_back(out_l.size());
          }
          out_l.insert(out_l.end(), blk_l.begin(),
                       blk_l.begin() + static_cast<std::ptrdiff_t>(got));
          if (ch == 2U) {
            out_r.insert(out_r.end(), blk_r.begin(),
                         blk_r.begin() + static_cast<std::ptrdiff_t>(got));
          }
        }

        REQUIRE(out_l.size() > 2048U);
        constexpr std::size_t skip = 24U;
        const std::size_t n = out_l.size() - skip - 24U;

        double sig_pow = 0.0;
        double err_pow = 0.0;
        for (std::size_t k = 0U; k < n; ++k) {
          const std::size_t idx = skip + k;
          const double src_pos = static_cast<double>(idx) * step;
          const double ref_l =
              amp * std::sin(two_pi * freq_hz * src_pos / static_cast<double>(src_rate));
          const double dl = static_cast<double>(out_l[idx]) - ref_l;
          sig_pow += ref_l * ref_l;
          err_pow += dl * dl;
          if (ch == 2U) {
            const double ref_r =
                amp * std::cos(two_pi * freq_hz * src_pos / static_cast<double>(src_rate));
            const double dr = static_cast<double>(out_r[idx]) - ref_r;
            sig_pow += ref_r * ref_r;
            err_pow += dr * dr;
          }
        }
        const double snr_db = 10.0 * std::log10(sig_pow / std::max(err_pow, 1e-18));
        INFO("PCM16 strided rate=" << src_rate << " ch=" << ch << " SNR=" << snr_db << " dB");
        CHECK(snr_db > 65.0);

        // Verify zero phase clicks across EVERY asymmetric chunk boundary.
        const double max_natural_step = amp * (two_pi * freq_hz / target_rate);
        for (const std::size_t b_idx : boundary_indices) {
          if (b_idx >= skip && b_idx < out_l.size()) {
            const double delta = std::abs(static_cast<double>(out_l[b_idx]) -
                                          static_cast<double>(out_l[b_idx - 1U]));
            CHECK(delta <= max_natural_step + 0.015);
          }
        }
      }
    }
  }

  SECTION("C0 smoothness across 1.005 fast-path handoff & mid-stream mono->stereo zero-bleed") {
    MultiRateConfig cfg{};
    cfg.source_rate_hz = 48000U;
    cfg.target_rate_hz = 48000U;
    cfg.channels = 1U;
    cfg.pitch_ratio = 1.0;
    MultiRateResampler rs(cfg);

    std::array<float, 256U> in_l{};
    std::array<float, 256U> out_l{};
    std::array<float, 256U> out_r{};
    std::vector<float> trace_l;

    std::uint64_t src_cursor = 0U;
    for (int block = 0; block < 16; ++block) {
      // Sweep pitch smoothly across 1.000 -> 1.005 -> 1.050 -> 1.600 (crossing band 0 -> band 1!).
      rs.SetPitchRatio(1.0 + (0.04 * static_cast<double>(block)));
      for (std::uint32_t s = 0U; s < 256U; ++s) {
        const double t = static_cast<double>(src_cursor + s) / target_rate;
        in_l[s] = static_cast<float>(amp * std::sin(two_pi * 1000.0 * t));
      }
      src_cursor += 256U;
      const float* in_ptr = in_l.data();
      REQUIRE(rs.PushPlanar(&in_ptr, 1U, 256U) == 256U);

      float* out_ptr = out_l.data();
      const std::uint32_t got = rs.ProcessPlanar(&out_ptr, 1U, 256U);
      trace_l.insert(trace_l.end(), out_l.begin(),
                     out_l.begin() + static_cast<std::ptrdiff_t>(got));
    }
    REQUIRE(trace_l.size() > 1024U);
    double max_delta = 0.0;
    for (std::size_t i = 8U; i < trace_l.size(); ++i) {
      const double d =
          std::abs(static_cast<double>(trace_l[i]) - static_cast<double>(trace_l[i - 1U]));
      max_delta = std::max(max_delta, d);
    }
    CHECK(max_delta < 0.20);

    // Mid-stream mono -> stereo Configure() must zero newly added channel history cleanly.
    cfg.channels = 2U;
    rs.Configure(cfg);
    std::array<float, 256U> zero_ch{};
    const std::array<const float*, 2> st_in = {in_l.data(), zero_ch.data()};
    REQUIRE(rs.PushPlanar(st_in.data(), 2U, 256U) == 256U);
    const std::array<float*, 2> st_out = {out_l.data(), out_r.data()};
    const std::uint32_t got_st = rs.ProcessPlanar(st_out.data(), 2U, 256U);
    REQUIRE(got_st > 0U);
    for (std::uint32_t i = 0U; i < got_st; ++i) {
      CHECK(std::abs(out_r[i]) < 1e-5F);
    }
  }

  SECTION("All 5 rates + strided PCM16 + MixIntoFrame perform strictly ZERO heap allocations") {
    std::array<std::int16_t, 128U * 2U> pcm{};
    std::array<float, 256U> in_l{};
    std::array<float, 256U> in_r{};
    std::array<float, 256U> out_l{};
    std::array<float, 256U> out_r{};
    pcm.fill(8192);
    in_l.fill(0.25F);
    in_r.fill(-0.25F);
    const std::array<const float*, 2> in_ptrs = {in_l.data(), in_r.data()};
    const std::array<float*, 2> out_ptrs = {out_l.data(), out_r.data()};
    AudioFrame mix_frame{};

    // Pre-instantiate one resampler per rate off the RT path.
    std::array<MultiRateResampler, 5> resamplers;
    for (std::size_t i = 0U; i < xbox_rates.size(); ++i) {
      resamplers[i].Configure(MultiRateConfig{
          .source_rate_hz = xbox_rates[i],
          .target_rate_hz = xello::apu::xaudio_sample_rate_hz,
          .channels = 2U,
      });
    }

    std::uint64_t total_allocs = 0U;
    {
      AllocationTrapScope trap;
      for (std::size_t i = 0U; i < xbox_rates.size(); ++i) {
        for (int iter = 0; iter < 8; ++iter) {
          (void)resamplers[i].PushInterleavedPcm16(pcm.data(), 2U, 128U);
          (void)resamplers[i].PushPlanar(in_ptrs.data(), 2U, 128U);
          (void)resamplers[i].ProcessPlanar(out_ptrs.data(), 2U, 128U);
          (void)resamplers[i].MixIntoFrame(&mix_frame, 0.2F, xello::apu::xaudio_frame_samples,
                                           true);
        }
      }
      total_allocs = trap.allocations();
    }
    CHECK(total_allocs == 0U);
  }
}
