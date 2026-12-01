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
  alignas(16) std::array<float, mixer_max_block_frames> const_inv_sqrt2_{};
  alignas(16) std::array<float, mixer_max_block_frames> const_lfe_gain_{};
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

  // Continuous streaming reservoir for AUHAL variable-size RT render callbacks.
  // First 3 samples of each channel hold cubic-Hermite history (indices 0, 1, 2).
  alignas(16) std::array<std::array<float, mixer_reservoir_capacity + mixer_history_samples>,
                         xaudio_channels> reservoir_{};
  std::uint32_t reservoir_count_ = 0U;  // Valid new samples beyond the 3 history slots.
  double reservoir_phase_ = 1.0;        // Fractional index in [1.0, 1.0 + reservoir_count_).
  double current_ratio_ = 1.0;
};

}  // namespace xello::apu
