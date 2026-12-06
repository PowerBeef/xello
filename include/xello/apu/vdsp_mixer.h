// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/apu/audio_system.h"
#include "xello/apu/spsc_ring_buffer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace xello::apu {

inline constexpr double min_drift_resample_ratio = 0.995;
inline constexpr double max_drift_resample_ratio = 1.005;
inline constexpr double min_multirate_step_ratio = 0.125;
inline constexpr double max_multirate_step_ratio = 4.0;
inline constexpr std::uint32_t min_multirate_sample_rate_hz = 8000U;
inline constexpr std::uint32_t max_multirate_sample_rate_hz = 192000U;
inline constexpr std::uint32_t multirate_sinc_taps = 16U;
inline constexpr std::uint32_t multirate_sinc_half_taps = multirate_sinc_taps / 2U;
inline constexpr std::uint32_t multirate_buffer_capacity = 2048U;
inline constexpr std::uint32_t mixer_max_block_frames = 1024U;
inline constexpr std::uint32_t mixer_reservoir_capacity = 2048U;
inline constexpr std::uint32_t mixer_history_samples = 3U;
inline constexpr std::uint32_t max_mixer_output_channels = 8U;

// Standard Xbox 360 5.1 channel indices (SMPTE / ITU-R BS.775).
enum class ChannelIndex : std::uint32_t {
  kFrontLeft = 0U,
  kFrontRight = 1U,
  kCenter = 2U,
  kLfe = 3U,
  kBackLeft = 4U,
  kBackRight = 5U,
};

struct MixerConfig {
  bool force_stereo = false;
  bool mute = false;
  float master_gain = 1.0F;
  float lfe_downmix_gain = 0.0F;  // Strict ITU-R BS.775-3 default is 0.0; optional LFE fold-in.
  std::uint32_t output_channels = 2U;  // Exact interleaved output channel stride (1..8+).
};

// 100% pure C++23 Accelerate vDSP mixer, ITU-R BS.775 5.1 -> stereo downmixer,
// big-endian float32/PCM16 guest converter, and smooth cubic-Hermite drift-absorbing
// micro-resampler.
//
// Real-time guarantee: ZERO dynamic heap allocations inside every processing method.
// All scratch and reservoir buffers are fixed-capacity inline arrays.
class VdspMixer {
 public:
  VdspMixer() noexcept;
  ~VdspMixer() = default;

  VdspMixer(const VdspMixer&) = delete;
  VdspMixer& operator=(const VdspMixer&) = delete;
  VdspMixer(VdspMixer&&) = delete;
  VdspMixer& operator=(VdspMixer&&) = delete;

  void Reset() noexcept;

  // Converts guest big-endian planar float32 (6 ch x 256 samples, Xbox 360 XAudio2 format)
  // into a host-endian planar AudioFrame, sanitizing non-finite values to 0.0F.
  static void ConvertGuestBigEndianFloatPlanar(std::span<const std::uint8_t> guest_bytes,
                                               AudioFrame* out_frame) noexcept;

  // Converts guest big-endian interleaved float32 (256 frames x 6 ch) into a planar AudioFrame.
  static void ConvertGuestBigEndianFloatInterleaved(std::span<const std::uint8_t> guest_bytes,
                                                    AudioFrame* out_frame) noexcept;

  // Converts guest big-endian interleaved PCM16 (samples_per_ch x channels) into planar float32
  // using Accelerate vDSP_vflt16 + vDSP_vsmul (1/32768.0F). Zero heap allocations.
  void ConvertGuestBigEndianPcm16(std::span<const std::uint8_t> guest_bytes,
                                  std::uint32_t samples_per_channel, std::uint32_t channels,
                                  AudioFrame* out_frame) noexcept;

  // Mixes (accumulates) src into dst with vDSP_vadd + vDSP_vclip([-1, 1]).
  static void AccumulateFrame(const AudioFrame& src, AudioFrame* dst) noexcept;

  // Computes the ITU-R BS.775-3 unity-peak normalization gain for 5.1 -> 2.0/1.0 downmix:
  //   1 / (1 + 2 * (1/sqrt(2)) + max(0, lfe_downmix_gain)).
  [[nodiscard]] static constexpr float DownmixNormGain(float lfe_downmix_gain = 0.0F) noexcept {
    constexpr float inv_sqrt2 = 0.70710678118654752440F;
    const float clamped_lfe = (lfe_downmix_gain > 0.0F) ? lfe_downmix_gain : 0.0F;
    return 1.0F / (1.0F + (2.0F * inv_sqrt2) + clamped_lfe);
  }

  // Computes smooth drift-absorbing resample ratio in [0.995, 1.005] from current SPSC queue depth.
  [[nodiscard]] double UpdateDriftRatio(std::uint32_t queued_frames,
                                        std::uint32_t max_queued_frames) noexcept;

  [[nodiscard]] double current_ratio() const noexcept { return current_ratio_; }
  void SetRatioForTesting(double ratio) noexcept;

  // Direct single-frame processing (zero heap allocations):
  //   - Performs ITU-R BS.775 5.1 -> stereo downmix (if config.force_stereo || output_channels ==
  //   2)
  //     or 6-channel passthrough via vDSP_vsmul / vDSP_vma / vDSP_vadd / vDSP_vclip.
  //   - Applies master_gain / mute.
  //   - Applies cubic-Hermite drift micro-resampling at `ratio` in [0.995, 1.005].
  // Returns the number of output frames written into `interleaved_out` (up to `max_out_frames`).
  [[nodiscard]] std::uint32_t ProcessFrame(const AudioFrame& input, float* interleaved_out,
                                           std::uint32_t max_out_frames, const MixerConfig& config,
                                           double ratio = 1.0) noexcept;

  // Streaming reservoir API used by the AUHAL real-time render callback to produce an exact
  // `out_frames` block (e.g. 128, 256, 512, or arbitrary CoreAudio frame counts) with continuous
  // phase across callbacks and zero heap allocations.
  void PushReservoirFrame(const AudioFrame& input) noexcept;
  [[nodiscard]] std::uint32_t ReservoirAvailableFrames() const noexcept { return reservoir_count_; }
  [[nodiscard]] std::uint32_t RequiredInputFramesFor(std::uint32_t out_frames,
                                                     double ratio) const noexcept;

  // Drains `out_frames` interleaved float32 samples from the internal reservoir using the exact
  // vDSP downmix + cubic-Hermite resampler. Caller must ensure ReservoirAvailableFrames() >=
  // RequiredInputFramesFor(out_frames, ratio) beforehand (or remaining samples are zero-padded).
  void RenderFromReservoir(float* interleaved_out, std::uint32_t out_frames,
                           const MixerConfig& config, double ratio) noexcept;

  // Anti-aliased integer-factor decimation backed directly by Accelerate vDSP_desamp.
  // Returns the number of decimated output samples written.
  [[nodiscard]] std::uint32_t DecimateWithFilter(std::span<const float> input,
                                                 std::uint32_t decimation_factor,
                                                 std::span<float> output) const noexcept;

 private:
  void DownmixPlanarBlock(const std::array<const float*, xaudio_channels>& in_ch,
                          std::uint32_t frame_count, const MixerConfig& config,
                          std::uint32_t out_channels) noexcept;

  // Pre-allocated fixed scratch buffers (zero heap allocations on RT path).
  alignas(16) std::array<float, mixer_max_block_frames> scratch_center_{};
  alignas(16) std::array<std::int16_t, xaudio_frame_floats> scratch_pcm16_{};
  alignas(
      16) std::array<std::array<float, mixer_max_block_frames>, xaudio_channels> scratch_mixed_{};
  alignas(16) std::array<std::array<float, mixer_max_block_frames + mixer_history_samples>,
                         xaudio_channels> scratch_resample_in_{};
  alignas(16)
      std::array<std::array<float, mixer_history_samples>, xaudio_channels> single_frame_history_{};
  double single_frame_phase_ = 1.0;
  bool single_frame_primed_ = false;
  bool single_frame_unity_history_valid_ = false;

  // Continuous streaming reservoir for AUHAL variable-size RT render callbacks.
  // First 3 samples of each channel hold cubic-Hermite history (indices 0, 1, 2).
  alignas(16) std::array<std::array<float, mixer_reservoir_capacity + mixer_history_samples>,
                         xaudio_channels> reservoir_{};
  std::uint32_t reservoir_count_ = 0U;  // Valid new samples beyond the 3 history slots.
  double reservoir_phase_ = 1.0;        // Fractional index in [1.0, 1.0 + reservoir_count_).
  double current_ratio_ = 1.0;
};

struct MultiRateConfig {
  std::uint32_t source_rate_hz = xaudio_sample_rate_hz;
  std::uint32_t target_rate_hz = xaudio_sample_rate_hz;
  std::uint32_t channels = 2U;  // 1..xaudio_channels
  double pitch_ratio = 1.0;     // Voice pitch ratio (e.g. engine RPM, clamped to [0.125, 4.0]).
  double drift_ratio = 1.0;     // Fractional crystal-drift ratio in [0.995, 1.005].
};

// Zero-allocation pure-C++23 polyphase windowed-sinc multi-rate resampler + Accelerate vDSP mixer
// supporting 22.05 / 24 / 32 / 44.1 / 48 kHz (and arbitrary [8..192] kHz) streams with fractional
// crystal-drift compensation, click-free mid-stream rate/pitch transitions, and seamless loop wrap.
class MultiRateResampler {
 public:
  struct PolyphaseTable;

  MultiRateResampler() noexcept;
  explicit MultiRateResampler(const MultiRateConfig& config) noexcept;
  ~MultiRateResampler() = default;

  MultiRateResampler(const MultiRateResampler&) = delete;
  MultiRateResampler& operator=(const MultiRateResampler&) = delete;
  MultiRateResampler(MultiRateResampler&&) = delete;
  MultiRateResampler& operator=(MultiRateResampler&&) = delete;

  void Reset() noexcept;
  void Configure(const MultiRateConfig& config) noexcept;
  void SetSourceRateHz(std::uint32_t source_rate_hz) noexcept;
  void SetPitchRatio(double pitch_ratio) noexcept;
  void SetDriftRatio(double drift_ratio) noexcept;

  [[nodiscard]] std::uint32_t source_rate_hz() const noexcept { return source_rate_hz_; }
  [[nodiscard]] std::uint32_t target_rate_hz() const noexcept { return target_rate_hz_; }
  [[nodiscard]] std::uint32_t channels() const noexcept { return channels_; }
  [[nodiscard]] double current_step_ratio() const noexcept { return current_step_; }
  [[nodiscard]] double target_step_ratio() const noexcept { return target_step_; }
  [[nodiscard]] std::uint32_t AvailableInputFrames() const noexcept { return input_count_; }
  [[nodiscard]] std::uint32_t FreeInputCapacity() const noexcept {
    return (input_count_ < multirate_buffer_capacity) ? (multirate_buffer_capacity - input_count_)
                                                      : 0U;
  }

  // Pushes planar float32 input samples into the streaming history buffer (zero heap allocations).
  // Returns the number of input frames accepted.
  [[nodiscard]] std::uint32_t PushPlanar(const float* const* channel_ptrs,
                                         std::uint32_t num_channels,
                                         std::uint32_t frame_count) noexcept;

  // Pushes host-endian interleaved PCM16 (e.g. decoded XMA2 subframes) using Accelerate
  // vDSP_vflt16 + vDSP_vsmul. Zero heap allocations. Returns input frames accepted.
  [[nodiscard]] std::uint32_t PushInterleavedPcm16(const std::int16_t* pcm_interleaved,
                                                   std::uint32_t num_channels,
                                                   std::uint32_t frame_count) noexcept;

  // Resamples up to `max_out_frames` into planar float32 output channels (zero heap allocations).
  // Returns exact output frames written.
  [[nodiscard]] std::uint32_t ProcessPlanar(float* const* out_channel_ptrs,
                                            std::uint32_t out_channels,
                                            std::uint32_t max_out_frames) noexcept;

  // Resamples and mixes directly into a 256-sample 6ch AudioFrame with per-voice gain via
  // Accelerate vDSP_vsma (zero heap allocations). Mono sources pan equally to FL/FR.
  [[nodiscard]] std::uint32_t MixIntoFrame(AudioFrame* dst_frame, float gain,
                                           std::uint32_t max_out_frames = xaudio_frame_samples,
                                           bool clip_output = false) noexcept;

 private:
  void RecomputeTargetStep() noexcept;
  void PrimeHistoryFromLeadingSamples(std::uint32_t appended_frames) noexcept;
  [[nodiscard]] float EvaluateSincSample(std::uint32_t ch, std::uint32_t idx, double frac,
                                         double step_ratio) const noexcept;

  const PolyphaseTable* table_ = nullptr;
  std::uint32_t source_rate_hz_ = xaudio_sample_rate_hz;
  std::uint32_t target_rate_hz_ = xaudio_sample_rate_hz;
  std::uint32_t channels_ = 2U;
  double pitch_ratio_ = 1.0;
  double drift_ratio_ = 1.0;
  double target_step_ = 1.0;
  double current_step_ = 1.0;
  double phase_ = static_cast<double>(multirate_sinc_half_taps);
  std::uint32_t input_count_ = 0U;
  bool primed_ = false;

  alignas(16) std::array<std::array<float, multirate_buffer_capacity + multirate_sinc_half_taps>,
                         xaudio_channels> buffer_{};
  alignas(
      16) std::array<std::array<float, xaudio_frame_samples>, xaudio_channels> scratch_mix_out_{};
};

}  // namespace xello::apu
