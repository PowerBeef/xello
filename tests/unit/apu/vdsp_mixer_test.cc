// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/vdsp_mixer.h"

#include "xmetal/apu/auhal_driver.h"
#include "xmetal/apu/spsc_ring_buffer.h"
#include "xmetal/base/endian.h"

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

using xmetal::apu::AudioFrame;
using xmetal::apu::AuhalDriver;
using xmetal::apu::AuhalDriverConfig;
using xmetal::apu::ChannelIndex;
using xmetal::apu::MixerConfig;
using xmetal::apu::SpscAudioRingBuffer;
using xmetal::apu::VdspMixer;

constexpr double sample_rate = 48000.0;
constexpr double two_pi = 2.0 * std::numbers::pi;

}  // namespace

TEST_CASE("VdspMixer ITU-R BS.775 5.1 -> stereo downmix, guest conversions, and vDSP_desamp",
          "[apu][vdsp]") {
  VdspMixer mixer;

  // 1. ITU-R BS.775-3 exact matrix check: L = FL + 0.7071*C + 0.7071*BL, R = FR + 0.7071*C +
  // 0.7071*BR.
  AudioFrame frame{};
  for (std::uint32_t i = 0U; i < xmetal::apu::xaudio_frame_samples; ++i) {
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

  std::array<float, xmetal::apu::xaudio_frame_samples * 2U> stereo_out{};
  MixerConfig cfg{};
  cfg.force_stereo = true;
  cfg.output_channels = 2U;

  const std::uint32_t written =
      mixer.ProcessFrame(frame, stereo_out.data(), xmetal::apu::xaudio_frame_samples, cfg, 1.0);
  REQUIRE(written == xmetal::apu::xaudio_frame_samples);

  constexpr float inv_sqrt2 = 0.7071067811865475F;
  double sig_power = 0.0;
  double err_power = 0.0;
  for (std::uint32_t i = 0U; i < written; ++i) {
    const double phase = two_pi * 1000.0 * static_cast<double>(i) / sample_rate;
    const float ref_l =
        (0.4F + (inv_sqrt2 * 0.2F) + (inv_sqrt2 * 0.15F)) * static_cast<float>(std::sin(phase));
    const float ref_r = (0.3F * static_cast<float>(std::cos(phase))) +
                        (inv_sqrt2 * 0.2F * static_cast<float>(std::sin(phase))) +
                        (inv_sqrt2 * 0.15F * static_cast<float>(std::cos(phase)));
    const double el = static_cast<double>(stereo_out[i * 2U]) - ref_l;
    const double er = static_cast<double>(stereo_out[(i * 2U) + 1U]) - ref_r;
    sig_power += (static_cast<double>(ref_l) * ref_l) + (static_cast<double>(ref_r) * ref_r);
    err_power += (el * el) + (er * er);
  }
  const double snr_db = (err_power > 0.0) ? (10.0 * std::log10(sig_power / err_power)) : 140.0;
  CHECK(snr_db > 100.0);

  // 2. Optional LFE fold-in + master_gain + mute + 5.1 passthrough + clipping.
  cfg.lfe_downmix_gain = 0.25F;
  cfg.master_gain = 0.5F;
  REQUIRE(mixer.ProcessFrame(frame, stereo_out.data(), xmetal::apu::xaudio_frame_samples, cfg,
                             1.0) == xmetal::apu::xaudio_frame_samples);
  CHECK(stereo_out[0U] == Catch::Approx(0.5F * (0.25F * 0.5F)).margin(1e-4F));

  cfg.mute = true;
  REQUIRE(mixer.ProcessFrame(frame, stereo_out.data(), xmetal::apu::xaudio_frame_samples, cfg,
                             1.0) == xmetal::apu::xaudio_frame_samples);
  CHECK(stereo_out[0U] == 0.0F);
  CHECK(stereo_out[1U] == 0.0F);

  std::array<float, xmetal::apu::xaudio_frame_samples * 6U> surround_out{};
  MixerConfig cfg51{};
  cfg51.force_stereo = false;
  cfg51.output_channels = 6U;
  REQUIRE(mixer.ProcessFrame(frame, surround_out.data(), xmetal::apu::xaudio_frame_samples, cfg51,
                             1.0) == xmetal::apu::xaudio_frame_samples);
  CHECK(surround_out[3U] == Catch::Approx(0.5F));  // LFE preserved on channel 3.

  // 3. Guest big-endian planar float32 (including NaN sanitization) & interleaved float32.
  std::array<std::uint8_t, xmetal::apu::xaudio_frame_bytes> guest_be{};
  for (std::uint32_t i = 0U; i < xmetal::apu::xaudio_frame_floats; ++i) {
    const float v = (i == 0U) ? std::numeric_limits<float>::quiet_NaN() : 0.25F;
    xmetal::base::StoreBigEndian<float>(guest_be.data() + (i * sizeof(float)), v);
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
    xmetal::base::StoreBigEndian<std::int16_t>(pcm16_mono_be.data() + (i * 2U), 16384);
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
  REQUIRE(mixer.ProcessFrame(frame, surround_out.data(), xmetal::apu::xaudio_frame_samples, cfg51,
                             1.0) == xmetal::apu::xaudio_frame_samples);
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
  CHECK(mixer.ReservoirAvailableFrames() <= xmetal::apu::mixer_reservoir_capacity);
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
      const std::uint32_t base_sample = f * xmetal::apu::xaudio_frame_samples;
      for (std::uint32_t i = 0U; i < xmetal::apu::xaudio_frame_samples; ++i) {
        const double t = static_cast<double>(base_sample + i);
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
      const double ref = amp * std::sin(two_pi * freq_hz * src_pos / sample_rate);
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

  // Verify drift ratio controller stays strictly within [0.995, 1.005] and locks to 1 queued frame.
  VdspMixer ctrl;
  CHECK(ctrl.UpdateDriftRatio(1U, 4U) == Catch::Approx(1.0));
  CHECK(ctrl.UpdateDriftRatio(2U, 4U) > 1.0);
  for (int i = 0; i < 100; ++i) {
    const double r_high = ctrl.UpdateDriftRatio(4U, 4U);
    CHECK(r_high >= xmetal::apu::min_drift_resample_ratio);
    CHECK(r_high <= xmetal::apu::max_drift_resample_ratio);
  }
  CHECK(ctrl.current_ratio() > 1.0);
  for (int i = 0; i < 100; ++i) {
    const double r_low = ctrl.UpdateDriftRatio(0U, 4U);
    CHECK(r_low >= xmetal::apu::min_drift_resample_ratio);
    CHECK(r_low <= xmetal::apu::max_drift_resample_ratio);
  }
  CHECK(ctrl.current_ratio() < 1.0);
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
  for (std::uint32_t i = 0U; i < xmetal::apu::xaudio_frame_samples; ++i) {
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
}
