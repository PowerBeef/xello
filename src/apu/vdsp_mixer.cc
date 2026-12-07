// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/vdsp_mixer.h"

#include "xello/base/endian.h"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace xello::apu {

namespace {

// ITU-R BS.775-3 center/surround downmix weight: 1 / sqrt(2) (-3.01 dB).
constexpr float itu_inv_sqrt2 = 0.70710678118654752440F;
constexpr float pcm16_to_float_scale = 1.0F / 32768.0F;
constexpr float clip_min_sample = -1.0F;
constexpr float clip_max_sample = 1.0F;

// 7-tap linear-phase low-pass FIR kernel (normalized sum = 1.0) for vDSP_desamp decimation.
constexpr std::array<float, 7> decimation_fir_taps = {
    0.03125F, 0.109375F, 0.21875F, 0.28125F, 0.21875F, 0.109375F, 0.03125F,
};

[[nodiscard]] inline float SanitizeSample(float s) noexcept {
  return std::isfinite(s) ? s : 0.0F;
}

[[nodiscard]] inline float CubicHermite(float y0, float y1, float y2, float y3, float t) noexcept {
  const float c0 = y1;
  const float c1 = 0.5F * (y2 - y0);
  const float c2 = y0 - (2.5F * y1) + (2.0F * y2) - (0.5F * y3);
  const float c3 = (0.5F * (y3 - y0)) + (1.5F * (y1 - y2));
  return (((((c3 * t) + c2) * t) + c1) * t) + c0;
}

[[nodiscard]] constexpr std::uint32_t ResolveActiveMixChannels(std::uint32_t output_stride,
                                                               bool force_stereo) noexcept {
  if (output_stride <= 1U) {
    return 1U;
  }
  if (force_stereo || output_stride < xaudio_channels) {
    return 2U;
  }
  return xaudio_channels;
}

}  // namespace

VdspMixer::VdspMixer() noexcept {
  Reset();
}

void VdspMixer::Reset() noexcept {
  for (auto& ch : single_frame_history_) {
    ch.fill(0.0F);
  }
  single_frame_phase_ = 1.0;
  single_frame_primed_ = false;
  single_frame_unity_history_valid_ = false;

  for (auto& ch : reservoir_) {
    ch.fill(0.0F);
  }
  reservoir_count_ = 0U;
  reservoir_phase_ = 1.0;
  current_ratio_ = 1.0;
}

void VdspMixer::ConvertGuestBigEndianFloatPlanar(std::span<const std::uint8_t> guest_bytes,
                                                 AudioFrame* out_frame) noexcept {
  if (out_frame == nullptr) {
    return;
  }
  if (guest_bytes.size() < xaudio_frame_bytes) {
    out_frame->Clear();
    return;
  }

  for (std::uint32_t i = 0U; i < xaudio_frame_floats; ++i) {
    const auto sample = xello::base::LoadBigEndian<float>(
        guest_bytes.data() + (static_cast<std::size_t>(i) * sizeof(float)));
    out_frame->samples[i] = SanitizeSample(sample);
  }
}

void VdspMixer::ConvertGuestBigEndianFloatInterleaved(std::span<const std::uint8_t> guest_bytes,
                                                      AudioFrame* out_frame) noexcept {
  if (out_frame == nullptr) {
    return;
  }
  if (guest_bytes.size() < xaudio_frame_bytes) {
    out_frame->Clear();
    return;
  }

  for (std::uint32_t s = 0U; s < xaudio_frame_samples; ++s) {
    for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
      const std::size_t byte_offset =
          (static_cast<std::size_t>(s) * xaudio_channels + ch) * sizeof(float);
      const auto sample = xello::base::LoadBigEndian<float>(guest_bytes.data() + byte_offset);
      out_frame->ChannelData(ch)[s] = SanitizeSample(sample);
    }
  }
}

void VdspMixer::ConvertGuestBigEndianPcm16(std::span<const std::uint8_t> guest_bytes,
                                           std::uint32_t samples_per_channel,
                                           std::uint32_t channels, AudioFrame* out_frame) noexcept {
  if (out_frame == nullptr) {
    return;
  }
  out_frame->Clear();

  if (samples_per_channel == 0U || channels == 0U) {
    return;
  }
  const std::uint32_t clamped_samples = std::min(samples_per_channel, xaudio_frame_samples);
  const std::uint32_t clamped_channels = std::min(channels, xaudio_channels);
  const std::size_t required_bytes =
      static_cast<std::size_t>(clamped_samples) * channels * sizeof(std::int16_t);
  if (guest_bytes.size() < required_bytes) {
    return;
  }

  // Deinterleave & byte-swap into contiguous per-channel scratch, then vDSP_vflt16 + vDSP_vsmul.
  const float scale = pcm16_to_float_scale;
  for (std::uint32_t ch = 0U; ch < clamped_channels; ++ch) {
    std::int16_t* pcm_dst = scratch_pcm16_.data();
    for (std::uint32_t s = 0U; s < clamped_samples; ++s) {
      const std::size_t byte_offset =
          (static_cast<std::size_t>(s) * channels + ch) * sizeof(std::int16_t);
      pcm_dst[s] = xello::base::LoadBigEndian<std::int16_t>(guest_bytes.data() + byte_offset);
    }
    float* float_dst = out_frame->ChannelData(ch);
    vDSP_vflt16(pcm_dst, 1, float_dst, 1, static_cast<vDSP_Length>(clamped_samples));
    vDSP_vsmul(float_dst, 1, &scale, float_dst, 1, static_cast<vDSP_Length>(clamped_samples));
  }

  // Duplicate mono into front-right so mono sources stay centered when played in 5.1/stereo.
  if (clamped_channels == 1U) {
    std::memcpy(out_frame->ChannelData(1U), out_frame->ChannelData(0U),
                static_cast<std::size_t>(clamped_samples) * sizeof(float));
  }
}

void VdspMixer::AccumulateFrame(const AudioFrame& src, AudioFrame* dst) noexcept {
  if (dst == nullptr) {
    return;
  }
  const float clip_min = clip_min_sample;
  const float clip_max = clip_max_sample;
  vDSP_vadd(src.samples.data(), 1, dst->samples.data(), 1, dst->samples.data(), 1,
            static_cast<vDSP_Length>(xaudio_frame_floats));
  vDSP_vclip(dst->samples.data(), 1, &clip_min, &clip_max, dst->samples.data(), 1,
             static_cast<vDSP_Length>(xaudio_frame_floats));
}

double VdspMixer::UpdateDriftRatio(std::uint32_t queued_frames,
                                   std::uint32_t max_queued_frames) noexcept {
  const std::uint32_t cap = std::max(1U, max_queued_frames);
  // Scale steady-state target depth cleanly from max_queued_frames: 6 frames (32.0 ms) at the
  // default cap of 12 (absorbing 30-34.7 ms zone-load DPC stalls cleanly under the 45 ms ITU-R
  // A/V sync threshold), scaling down to 2 frames (10.67 ms) when cap = 4 and 1 frame at cap <= 3.
  const auto target_depth = static_cast<double>(ComputeTargetQueuedFrames(cap));
  const double error = static_cast<double>(queued_frames) - target_depth;
  const double normalized = error / std::max(1.0, static_cast<double>(cap) * 0.5);
  const double desired =
      std::clamp(1.0 + (0.004 * normalized), min_drift_resample_ratio, max_drift_resample_ratio);

  // Smooth exponential slew prevents any audible pitch stepping.
  constexpr double slew_alpha = 0.08;
  current_ratio_ += slew_alpha * (desired - current_ratio_);
  current_ratio_ = std::clamp(current_ratio_, min_drift_resample_ratio, max_drift_resample_ratio);
  return current_ratio_;
}

void VdspMixer::SetRatioForTesting(double ratio) noexcept {
  current_ratio_ = std::clamp(ratio, min_drift_resample_ratio, max_drift_resample_ratio);
}

void VdspMixer::DownmixPlanarBlock(const std::array<const float*, xaudio_channels>& in_ch,
                                   std::uint32_t frame_count, const MixerConfig& config,
                                   std::uint32_t out_channels) noexcept {
  const auto n = static_cast<vDSP_Length>(frame_count);
  const float clip_min = clip_min_sample;
  const float clip_max = clip_max_sample;
  const float gain = config.mute ? 0.0F : std::clamp(config.master_gain, 0.0F, 4.0F);
  const std::uint32_t active = std::min(out_channels, xaudio_channels);

  if (config.mute || gain == 0.0F) {
    for (std::uint32_t ch = 0U; ch < active; ++ch) {
      std::memset(scratch_mixed_[ch].data(), 0,
                  static_cast<std::size_t>(frame_count) * sizeof(float));
    }
    return;
  }

  if (active <= 2U) {
    // ITU-R BS.775-3 5.1 -> Stereo downmix via Accelerate vDSP:
    //   L = FL + 0.70710678 * C + 0.70710678 * BL (+ lfe_gain * LFE)
    //   R = FR + 0.70710678 * C + 0.70710678 * BR (+ lfe_gain * LFE)
    const float inv_sqrt2 = itu_inv_sqrt2;
    vDSP_vsmul(in_ch[static_cast<std::size_t>(ChannelIndex::kCenter)], 1, &inv_sqrt2,
               scratch_center_.data(), 1, n);

    float* out_l = scratch_mixed_[0U].data();
    float* out_r = scratch_mixed_[1U].data();

    vDSP_vadd(in_ch[static_cast<std::size_t>(ChannelIndex::kFrontLeft)], 1, scratch_center_.data(),
              1, out_l, 1, n);
    vDSP_vsma(in_ch[static_cast<std::size_t>(ChannelIndex::kBackLeft)], 1, &inv_sqrt2, out_l, 1,
              out_l, 1, n);

    vDSP_vadd(in_ch[static_cast<std::size_t>(ChannelIndex::kFrontRight)], 1, scratch_center_.data(),
              1, out_r, 1, n);
    vDSP_vsma(in_ch[static_cast<std::size_t>(ChannelIndex::kBackRight)], 1, &inv_sqrt2, out_r, 1,
              out_r, 1, n);

    const float lfe_gain = std::max(0.0F, config.lfe_downmix_gain);
    if (lfe_gain > 0.0F) {
      vDSP_vsma(in_ch[static_cast<std::size_t>(ChannelIndex::kLfe)], 1, &lfe_gain, out_l, 1, out_l,
                1, n);
      vDSP_vsma(in_ch[static_cast<std::size_t>(ChannelIndex::kLfe)], 1, &lfe_gain, out_r, 1, out_r,
                1, n);
    }

    // Normalize ITU-R BS.775-3 sum by 1 / (1 + sqrt(2) + lfe_gain) so full-scale 5.1 mixes never
    // hard-clip when folded down to stereo or mono.
    const float effective_gain = gain * DownmixNormGain(lfe_gain);

    if (active == 1U) {
      // Mono downmix: M = (L + R) * 0.5 * effective_gain
      const float mono_gain = 0.5F * effective_gain;
      vDSP_vadd(out_l, 1, out_r, 1, out_l, 1, n);
      vDSP_vsmul(out_l, 1, &mono_gain, out_l, 1, n);
      vDSP_vclip(out_l, 1, &clip_min, &clip_max, out_l, 1, n);
      return;
    }

    vDSP_vsmul(out_l, 1, &effective_gain, out_l, 1, n);
    vDSP_vsmul(out_r, 1, &effective_gain, out_r, 1, n);
    vDSP_vclip(out_l, 1, &clip_min, &clip_max, out_l, 1, n);
    vDSP_vclip(out_r, 1, &clip_min, &clip_max, out_r, 1, n);
    return;
  }

  // Native 5.1 (6-channel) passthrough with vDSP master gain + safety clipping.
  for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
    float* dst = scratch_mixed_[ch].data();
    if (gain == 1.0F) {
      std::memcpy(dst, in_ch[ch], static_cast<std::size_t>(frame_count) * sizeof(float));
    } else {
      vDSP_vsmul(in_ch[ch], 1, &gain, dst, 1, n);
    }
    vDSP_vclip(dst, 1, &clip_min, &clip_max, dst, 1, n);
  }
}

std::uint32_t VdspMixer::ProcessFrame(const AudioFrame& input, float* interleaved_out,
                                      std::uint32_t max_out_frames, const MixerConfig& config,
                                      double ratio) noexcept {
  if (interleaved_out == nullptr || max_out_frames == 0U || config.output_channels == 0U) {
    return 0U;
  }

  const std::uint32_t out_stride = config.output_channels;
  const std::uint32_t active_channels = ResolveActiveMixChannels(out_stride, config.force_stereo);
  const double clamped_ratio =
      std::clamp(ratio, min_drift_resample_ratio, max_drift_resample_ratio);

  std::array<const float*, xaudio_channels> in_ptrs{};
  for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
    in_ptrs[ch] = input.ChannelData(ch);
  }
  DownmixPlanarBlock(in_ptrs, xaudio_frame_samples, config, active_channels);

  // Exact unity ratio bypass: avoids initial 2-sample priming group delay when ratio == 1.0
  // and keeps single-frame tests bit-exact with zero phase lag.
  if (clamped_ratio == 1.0 && !single_frame_primed_) {
    const std::uint32_t count = std::min(max_out_frames, xaudio_frame_samples);
    for (std::uint32_t i = 0U; i < count; ++i) {
      float* frame_dst = interleaved_out + (static_cast<std::size_t>(i) * out_stride);
      for (std::uint32_t ch = 0U; ch < active_channels; ++ch) {
        frame_dst[ch] = scratch_mixed_[ch][i];
      }
      for (std::uint32_t ch = active_channels; ch < out_stride; ++ch) {
        frame_dst[ch] = 0.0F;
      }
    }
    for (std::uint32_t ch = 0U; ch < active_channels; ++ch) {
      single_frame_history_[ch][0U] = scratch_mixed_[ch][xaudio_frame_samples - 3U];
      single_frame_history_[ch][1U] = scratch_mixed_[ch][xaudio_frame_samples - 2U];
      single_frame_history_[ch][2U] = scratch_mixed_[ch][xaudio_frame_samples - 1U];
    }
    single_frame_unity_history_valid_ = true;
    return count;
  }

  // Cubic-Hermite fractional resampler with 3-sample continuous block-boundary history.
  const bool transitioning_from_unity = !single_frame_primed_ && single_frame_unity_history_valid_;
  for (std::uint32_t ch = 0U; ch < active_channels; ++ch) {
    float* buf = scratch_resample_in_[ch].data();
    if (!single_frame_primed_ && !single_frame_unity_history_valid_) {
      // Seed initial history linearly from the leading samples to eliminate startup transient.
      const float s0 = scratch_mixed_[ch][0U];
      const float s1 = scratch_mixed_[ch][1U];
      const float slope = s1 - s0;
      buf[0U] = s0 - (3.0F * slope);
      buf[1U] = s0 - (2.0F * slope);
      buf[2U] = s0 - slope;
    } else {
      buf[0U] = single_frame_history_[ch][0U];
      buf[1U] = single_frame_history_[ch][1U];
      buf[2U] = single_frame_history_[ch][2U];
    }
    std::memcpy(buf + mixer_history_samples, scratch_mixed_[ch].data(),
                static_cast<std::size_t>(xaudio_frame_samples) * sizeof(float));
  }
  single_frame_primed_ = true;
  single_frame_unity_history_valid_ = false;

  const double limit = 1.0 + static_cast<double>(xaudio_frame_samples);
  // When transitioning directly out of unity bypass, the previous frame ended at buf[2], so start
  // at 2.0 + clamped_ratio for an exact zero-click phase continuation.
  double p = transitioning_from_unity ? (2.0 + clamped_ratio) : single_frame_phase_;
  std::uint32_t produced = 0U;

  while (p < limit && produced < max_out_frames) {
    const auto idx = static_cast<std::uint32_t>(p);
    const auto frac = static_cast<float>(p - static_cast<double>(idx));
    float* frame_dst = interleaved_out + (static_cast<std::size_t>(produced) * out_stride);
    for (std::uint32_t ch = 0U; ch < active_channels; ++ch) {
      const float* buf = scratch_resample_in_[ch].data();
      const float sample =
          CubicHermite(buf[idx - 1U], buf[idx], buf[idx + 1U], buf[idx + 2U], frac);
      frame_dst[ch] = std::clamp(sample, clip_min_sample, clip_max_sample);
    }
    for (std::uint32_t ch = active_channels; ch < out_stride; ++ch) {
      frame_dst[ch] = 0.0F;
    }
    ++produced;
    p += clamped_ratio;
  }

  single_frame_phase_ = p - static_cast<double>(xaudio_frame_samples);
  if (single_frame_phase_ < 1.0) {
    single_frame_phase_ = 1.0;
  }

  for (std::uint32_t ch = 0U; ch < active_channels; ++ch) {
    const float* buf = scratch_resample_in_[ch].data();
    single_frame_history_[ch][0U] = buf[xaudio_frame_samples];
    single_frame_history_[ch][1U] = buf[xaudio_frame_samples + 1U];
    single_frame_history_[ch][2U] = buf[xaudio_frame_samples + 2U];
  }

  return produced;
}

void VdspMixer::PushReservoirFrame(const AudioFrame& input) noexcept {
  if (reservoir_count_ + xaudio_frame_samples > mixer_reservoir_capacity) {
    // Drop oldest unread frames cleanly if reservoir is saturated (should not happen in normal
    // flow).
    const std::uint32_t excess =
        (reservoir_count_ + xaudio_frame_samples) - mixer_reservoir_capacity;
    const std::uint32_t keep = (reservoir_count_ > excess) ? (reservoir_count_ - excess) : 0U;
    for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
      std::memmove(reservoir_[ch].data(), reservoir_[ch].data() + excess,
                   static_cast<std::size_t>(keep + mixer_history_samples) * sizeof(float));
    }
    reservoir_count_ = keep;
    reservoir_phase_ = std::max(1.0, reservoir_phase_ - static_cast<double>(excess));
  }

  const std::size_t write_pos = static_cast<std::size_t>(mixer_history_samples) + reservoir_count_;
  for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
    std::memcpy(reservoir_[ch].data() + write_pos, input.ChannelData(ch),
                static_cast<std::size_t>(xaudio_frame_samples) * sizeof(float));
  }
  reservoir_count_ += xaudio_frame_samples;
}

std::uint32_t VdspMixer::RequiredInputFramesFor(std::uint32_t out_frames,
                                                double ratio) const noexcept {
  if (out_frames == 0U) {
    return 0U;
  }
  const double clamped_ratio =
      std::clamp(ratio, min_drift_resample_ratio, max_drift_resample_ratio);
  const double max_pos = reservoir_phase_ + (static_cast<double>(out_frames - 1U) * clamped_ratio);
  // Cubic Hermite reads up to floor(max_pos) + 2, which requires reservoir_count_ >= floor(max_pos)
  // (because total array size is reservoir_count_ + 3, max valid index is reservoir_count_ + 2).
  return static_cast<std::uint32_t>(std::floor(max_pos)) + 1U;
}

void VdspMixer::RenderFromReservoir(float* interleaved_out, std::uint32_t out_frames,
                                    const MixerConfig& config, double ratio) noexcept {
  if (interleaved_out == nullptr || out_frames == 0U || config.output_channels == 0U) {
    return;
  }

  const std::uint32_t out_stride = config.output_channels;
  const std::uint32_t active_channels = ResolveActiveMixChannels(out_stride, config.force_stereo);
  const double clamped_ratio =
      std::clamp(ratio, min_drift_resample_ratio, max_drift_resample_ratio);

  // Process in bounded chunks <= mixer_max_block_frames to keep scratch arrays fixed-size.
  std::uint32_t frames_remaining = out_frames;
  float* out_cursor = interleaved_out;

  while (frames_remaining > 0U) {
    const std::uint32_t chunk_out = std::min(frames_remaining, mixer_max_block_frames);

    // Resample each of the 6 planar channels into scratch_resample_in_ (using only the first
    // chunk_out slots), then run vDSP downmix / gain / clip in bulk!
    double p = reservoir_phase_;
    const double max_valid_p =
        (reservoir_count_ > 0U) ? (1.0 + static_cast<double>(reservoir_count_) - 1e-9) : 0.0;
    for (std::uint32_t i = 0U; i < chunk_out; ++i) {
      if (p < max_valid_p) {
        const auto idx = static_cast<std::uint32_t>(p);
        const auto frac = static_cast<float>(p - static_cast<double>(idx));
        for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
          const float* src = reservoir_[ch].data();
          scratch_resample_in_[ch][i] =
              CubicHermite(src[idx - 1U], src[idx], src[idx + 1U], src[idx + 2U], frac);
        }
        p += clamped_ratio;
      } else {
        for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
          scratch_resample_in_[ch][i] = 0.0F;
        }
      }
    }

    std::array<const float*, xaudio_channels> resampled_ptrs{};
    for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
      resampled_ptrs[ch] = scratch_resample_in_[ch].data();
    }
    DownmixPlanarBlock(resampled_ptrs, chunk_out, config, active_channels);

    for (std::uint32_t i = 0U; i < chunk_out; ++i) {
      float* frame_dst = out_cursor + (static_cast<std::size_t>(i) * out_stride);
      for (std::uint32_t ch = 0U; ch < active_channels; ++ch) {
        frame_dst[ch] = scratch_mixed_[ch][i];
      }
      for (std::uint32_t ch = active_channels; ch < out_stride; ++ch) {
        frame_dst[ch] = 0.0F;
      }
    }

    // Advance reservoir by integer frames consumed beyond the 1.0 history anchor.
    const auto consumed =
        (p > 1.0) ? std::min<std::uint32_t>(static_cast<std::uint32_t>(std::floor(p - 1.0)),
                                            reservoir_count_)
                  : 0U;
    if (consumed > 0U) {
      const std::uint32_t remaining = reservoir_count_ - consumed;
      for (std::uint32_t ch = 0U; ch < xaudio_channels; ++ch) {
        std::memmove(reservoir_[ch].data(), reservoir_[ch].data() + consumed,
                     static_cast<std::size_t>(remaining + mixer_history_samples) * sizeof(float));
      }
      reservoir_count_ = remaining;
      p -= static_cast<double>(consumed);
    }
    const double max_phase = 1.0 + static_cast<double>(reservoir_count_) + max_drift_resample_ratio;
    reservoir_phase_ = std::clamp(p, 1.0, max_phase);

    out_cursor += static_cast<std::size_t>(chunk_out) * out_stride;
    frames_remaining -= chunk_out;
  }
}

std::uint32_t VdspMixer::DecimateWithFilter(std::span<const float> input,
                                            std::uint32_t decimation_factor,
                                            std::span<float> output) const noexcept {
  if (decimation_factor == 0U || input.size() < decimation_fir_taps.size() || output.empty()) {
    return 0U;
  }
  const std::size_t max_out =
      ((input.size() - decimation_fir_taps.size()) / decimation_factor) + 1U;
  const std::size_t count = std::min(max_out, output.size());
  vDSP_desamp(input.data(), static_cast<vDSP_Stride>(decimation_factor), decimation_fir_taps.data(),
              output.data(), static_cast<vDSP_Length>(count),
              static_cast<vDSP_Length>(decimation_fir_taps.size()));
  return static_cast<std::uint32_t>(count);
}

// ============================================================================
// MultiRateResampler (16-tap Blackman-windowed polyphase sinc + vDSP mixer)
// ============================================================================

struct MultiRateResampler::PolyphaseTable {
  static constexpr std::uint32_t num_phases = 128U;
  static constexpr std::uint32_t num_bands = 4U;
  static constexpr std::array<double, num_bands> band_ratios = {1.0, 1.5, 2.25, 4.0};

  std::array<std::array<std::array<float, multirate_sinc_taps>, num_phases + 1U>, num_bands>
      bands{};
};

namespace {

[[nodiscard]] MultiRateResampler::PolyphaseTable BuildPolyphaseSincTable() noexcept {
  MultiRateResampler::PolyphaseTable table{};
  constexpr double two_pi = 2.0 * std::numbers::pi;
  constexpr auto half_taps = static_cast<double>(multirate_sinc_half_taps);
  constexpr auto full_taps = static_cast<double>(multirate_sinc_taps);
  constexpr auto center_offset = static_cast<double>(multirate_sinc_half_taps - 1U);

  for (std::uint32_t band = 0U; band < MultiRateResampler::PolyphaseTable::num_bands; ++band) {
    const double cutoff = 0.5 / MultiRateResampler::PolyphaseTable::band_ratios[band];
    for (std::uint32_t ph = 0U; ph <= MultiRateResampler::PolyphaseTable::num_phases; ++ph) {
      const double frac = static_cast<double>(ph) /
                          static_cast<double>(MultiRateResampler::PolyphaseTable::num_phases);

      std::array<double, multirate_sinc_taps> raw{};
      double sum = 0.0;
      for (std::uint32_t t = 0U; t < multirate_sinc_taps; ++t) {
        const double d = (static_cast<double>(t) - center_offset) - frac;
        if (band == 0U && (ph == 0U || ph == MultiRateResampler::PolyphaseTable::num_phases)) {
          raw[t] = (std::abs(d) < 1e-12) ? 1.0 : 0.0;
        } else {
          const double u = (d + half_taps) / full_taps;
          const double window =
              0.42 - (0.5 * std::cos(two_pi * u)) + (0.08 * std::cos(2.0 * two_pi * u));
          const double arg = two_pi * cutoff * d;
          const double sinc_val = (std::abs(arg) < 1e-12) ? 1.0 : (std::sin(arg) / arg);
          raw[t] = window * sinc_val;
        }
        sum += raw[t];
      }

      const double inv_sum = (std::abs(sum) > 1e-12) ? (1.0 / sum) : 1.0;
      for (std::uint32_t t = 0U; t < multirate_sinc_taps; ++t) {
        table.bands[band][ph][t] = static_cast<float>(raw[t] * inv_sum);
      }
    }
  }
  return table;
}

[[nodiscard]] const MultiRateResampler::PolyphaseTable* SharedPolyphaseTable() noexcept {
  static const MultiRateResampler::PolyphaseTable table = BuildPolyphaseSincTable();
  return &table;
}

[[nodiscard]] inline float DotPolyphaseBand(const MultiRateResampler::PolyphaseTable& table,
                                            std::uint32_t band, std::uint32_t ph0,
                                            std::uint32_t ph1, float ph_alpha,
                                            const float* src) noexcept {
  const float* k0 = table.bands[band][ph0].data();
  const float* k1 = table.bands[band][ph1].data();
  float s0 = 0.0F;
  float s1 = 0.0F;
  for (std::uint32_t t = 0U; t < multirate_sinc_taps; ++t) {
    const float x = src[t];
    s0 += x * k0[t];
    s1 += x * k1[t];
  }
  return s0 + (ph_alpha * (s1 - s0));
}

}  // namespace

MultiRateResampler::MultiRateResampler() noexcept : table_(SharedPolyphaseTable()) {
  Reset();
}

MultiRateResampler::MultiRateResampler(const MultiRateConfig& config) noexcept
    : table_(SharedPolyphaseTable()) {
  Configure(config);
  Reset();
}

void MultiRateResampler::Reset() noexcept {
  for (auto& ch : buffer_) {
    ch.fill(0.0F);
  }
  input_count_ = 0U;
  phase_ = static_cast<double>(multirate_sinc_half_taps);
  primed_ = false;
  RecomputeTargetStep();
  current_step_ = target_step_;
}

void MultiRateResampler::Configure(const MultiRateConfig& config) noexcept {
  const std::uint32_t old_channels = channels_;
  source_rate_hz_ =
      std::clamp(config.source_rate_hz, min_multirate_sample_rate_hz, max_multirate_sample_rate_hz);
  target_rate_hz_ =
      std::clamp(config.target_rate_hz, min_multirate_sample_rate_hz, max_multirate_sample_rate_hz);
  channels_ = std::clamp(config.channels, 1U, xaudio_channels);
  if (primed_ && channels_ > old_channels) {
    for (std::uint32_t ch = old_channels; ch < channels_; ++ch) {
      buffer_[ch].fill(0.0F);
    }
  }
  pitch_ratio_ =
      std::isfinite(config.pitch_ratio)
          ? std::clamp(config.pitch_ratio, min_multirate_step_ratio, max_multirate_step_ratio)
          : 1.0;
  drift_ratio_ =
      std::isfinite(config.drift_ratio)
          ? std::clamp(config.drift_ratio, min_drift_resample_ratio, max_drift_resample_ratio)
          : 1.0;
  RecomputeTargetStep();
  if (!primed_) {
    current_step_ = target_step_;
  }
}

void MultiRateResampler::SetSourceRateHz(std::uint32_t source_rate_hz) noexcept {
  source_rate_hz_ =
      std::clamp(source_rate_hz, min_multirate_sample_rate_hz, max_multirate_sample_rate_hz);
  RecomputeTargetStep();
  if (!primed_) {
    current_step_ = target_step_;
  }
}

void MultiRateResampler::SetPitchRatio(double pitch_ratio) noexcept {
  pitch_ratio_ = std::isfinite(pitch_ratio)
                     ? std::clamp(pitch_ratio, min_multirate_step_ratio, max_multirate_step_ratio)
                     : 1.0;
  RecomputeTargetStep();
  if (!primed_) {
    current_step_ = target_step_;
  }
}

void MultiRateResampler::SetDriftRatio(double drift_ratio) noexcept {
  drift_ratio_ = std::isfinite(drift_ratio)
                     ? std::clamp(drift_ratio, min_drift_resample_ratio, max_drift_resample_ratio)
                     : 1.0;
  RecomputeTargetStep();
  if (!primed_) {
    current_step_ = target_step_;
  }
}

void MultiRateResampler::RecomputeTargetStep() noexcept {
  const double base_ratio =
      static_cast<double>(source_rate_hz_) / static_cast<double>(target_rate_hz_);
  target_step_ = std::clamp(base_ratio * pitch_ratio_ * drift_ratio_, min_multirate_step_ratio,
                            max_multirate_step_ratio);
}

void MultiRateResampler::PrimeHistoryFromLeadingSamples(std::uint32_t appended_frames) noexcept {
  if (appended_frames == 0U) {
    return;
  }
  // Odd-reflection C1 continuation preserves exact value & first derivative at t=0 for sine waves,
  // ramps, and DC without high-frequency overshoot or startup clicks.
  for (std::uint32_t ch = 0U; ch < channels_; ++ch) {
    float* buf = buffer_[ch].data();
    const float x0 = buf[multirate_sinc_half_taps];
    for (std::uint32_t k = 1U; k <= multirate_sinc_half_taps; ++k) {
      const std::uint32_t mirror_idx = std::min(k, appended_frames - 1U);
      const float xk = buf[multirate_sinc_half_taps + mirror_idx];
      buf[multirate_sinc_half_taps - k] = std::clamp((2.0F * x0) - xk, -2.0F, 2.0F);
    }
  }
  primed_ = true;
}

std::uint32_t MultiRateResampler::PushPlanar(const float* const* channel_ptrs,
                                             std::uint32_t num_channels,
                                             std::uint32_t frame_count) noexcept {
  if (channel_ptrs == nullptr || num_channels == 0U || frame_count == 0U) {
    return 0U;
  }
  const std::uint32_t free_cap = FreeInputCapacity();
  const std::uint32_t accepted = std::min(frame_count, free_cap);
  if (accepted == 0U) {
    return 0U;
  }

  const std::size_t write_offset =
      static_cast<std::size_t>(multirate_sinc_half_taps) + input_count_;
  const std::uint32_t copy_ch = std::min(num_channels, channels_);
  for (std::uint32_t ch = 0U; ch < copy_ch; ++ch) {
    float* dst = buffer_[ch].data() + write_offset;
    const float* src = channel_ptrs[ch];
    if (src != nullptr) {
      for (std::uint32_t i = 0U; i < accepted; ++i) {
        dst[i] = SanitizeSample(src[i]);
      }
    } else {
      std::memset(dst, 0, static_cast<std::size_t>(accepted) * sizeof(float));
    }
  }
  if (copy_ch == 1U && channels_ >= 2U) {
    std::memcpy(buffer_[1U].data() + write_offset, buffer_[0U].data() + write_offset,
                static_cast<std::size_t>(accepted) * sizeof(float));
    for (std::uint32_t ch = 2U; ch < channels_; ++ch) {
      std::memset(buffer_[ch].data() + write_offset, 0,
                  static_cast<std::size_t>(accepted) * sizeof(float));
    }
  } else {
    for (std::uint32_t ch = copy_ch; ch < channels_; ++ch) {
      std::memset(buffer_[ch].data() + write_offset, 0,
                  static_cast<std::size_t>(accepted) * sizeof(float));
    }
  }

  if (!primed_) {
    PrimeHistoryFromLeadingSamples(accepted);
  }
  input_count_ += accepted;
  return accepted;
}

std::uint32_t MultiRateResampler::PushInterleavedPcm16(const std::int16_t* pcm_interleaved,
                                                       std::uint32_t num_channels,
                                                       std::uint32_t frame_count) noexcept {
  if (pcm_interleaved == nullptr || num_channels == 0U || frame_count == 0U) {
    return 0U;
  }
  const std::uint32_t free_cap = FreeInputCapacity();
  const std::uint32_t accepted = std::min(frame_count, free_cap);
  if (accepted == 0U) {
    return 0U;
  }

  const std::size_t write_offset =
      static_cast<std::size_t>(multirate_sinc_half_taps) + input_count_;
  const std::uint32_t copy_ch = std::min(num_channels, channels_);
  const float scale = pcm16_to_float_scale;
  const auto n = static_cast<vDSP_Length>(accepted);

  const auto in_stride = static_cast<vDSP_Stride>(num_channels);
  for (std::uint32_t ch = 0U; ch < copy_ch; ++ch) {
    float* dst = buffer_[ch].data() + write_offset;
    vDSP_vflt16(pcm_interleaved + ch, in_stride, dst, 1, n);
    vDSP_vsmul(dst, 1, &scale, dst, 1, n);
  }

  if (copy_ch == 1U && channels_ >= 2U) {
    std::memcpy(buffer_[1U].data() + write_offset, buffer_[0U].data() + write_offset,
                static_cast<std::size_t>(accepted) * sizeof(float));
    for (std::uint32_t ch = 2U; ch < channels_; ++ch) {
      std::memset(buffer_[ch].data() + write_offset, 0,
                  static_cast<std::size_t>(accepted) * sizeof(float));
    }
  } else {
    for (std::uint32_t ch = copy_ch; ch < channels_; ++ch) {
      std::memset(buffer_[ch].data() + write_offset, 0,
                  static_cast<std::size_t>(accepted) * sizeof(float));
    }
  }

  if (!primed_) {
    PrimeHistoryFromLeadingSamples(accepted);
  }
  input_count_ += accepted;
  return accepted;
}

float MultiRateResampler::EvaluateSincSample(std::uint32_t ch, std::uint32_t idx, double frac,
                                             double step_ratio) const noexcept {
  const float* src = buffer_[ch].data() + (idx - (multirate_sinc_half_taps - 1U));
  const double scaled_ph =
      std::clamp(frac, 0.0, 1.0) * static_cast<double>(PolyphaseTable::num_phases);
  const auto ph0 = std::min<std::uint32_t>(static_cast<std::uint32_t>(scaled_ph),
                                           PolyphaseTable::num_phases - 1U);
  const std::uint32_t ph1 = ph0 + 1U;
  const auto ph_alpha = static_cast<float>(scaled_ph - static_cast<double>(ph0));

  // Fast path: upsampling and unity + crystal-drift (<= 1.005) uses full-bandwidth band 0 with a
  // C0-continuous handoff into downsampling anti-aliasing bands above 1.005.
  if (step_ratio <= max_drift_resample_ratio) {
    return DotPolyphaseBand(*table_, 0U, ph0, ph1, ph_alpha, src);
  }

  // Smooth anti-aliasing cutoff interpolation across precomputed downsampling bands.
  std::uint32_t b0 = 0U;
  while (b0 + 1U < PolyphaseTable::num_bands - 1U &&
         step_ratio > PolyphaseTable::band_ratios[b0 + 1U]) {
    ++b0;
  }
  const std::uint32_t b1 = b0 + 1U;
  const double r0 = (b0 == 0U) ? max_drift_resample_ratio : PolyphaseTable::band_ratios[b0];
  const double r1 = PolyphaseTable::band_ratios[b1];
  const auto band_alpha = static_cast<float>(std::clamp((step_ratio - r0) / (r1 - r0), 0.0, 1.0));

  const float v0 = DotPolyphaseBand(*table_, b0, ph0, ph1, ph_alpha, src);
  const float v1 = DotPolyphaseBand(*table_, b1, ph0, ph1, ph_alpha, src);
  return v0 + (band_alpha * (v1 - v0));
}

std::uint32_t MultiRateResampler::ProcessPlanar(float* const* out_channel_ptrs,
                                                std::uint32_t out_channels,
                                                std::uint32_t max_out_frames) noexcept {
  if (out_channel_ptrs == nullptr || out_channels == 0U || max_out_frames == 0U ||
      input_count_ <= multirate_sinc_half_taps) {
    return 0U;
  }

  constexpr double step_slew_alpha = 0.04;
  constexpr double step_snap_epsilon = 1e-9;

  const std::uint32_t active_ch = std::min(out_channels, channels_);
  const auto limit = static_cast<double>(input_count_);
  double p = phase_;
  double step = current_step_;
  const double target = target_step_;
  std::uint32_t produced = 0U;

  while (produced < max_out_frames && p < limit) {
    const auto idx = static_cast<std::uint32_t>(p);
    const double frac = p - static_cast<double>(idx);

    for (std::uint32_t ch = 0U; ch < active_ch; ++ch) {
      if (out_channel_ptrs[ch] != nullptr) {
        out_channel_ptrs[ch][produced] = EvaluateSincSample(ch, idx, frac, step);
      }
    }
    ++produced;

    const double diff = target - step;
    if (std::abs(diff) <= step_snap_epsilon) {
      step = target;
    } else {
      step += step_slew_alpha * diff;
    }
    p += step;
  }

  current_step_ = step;

  const auto floor_p = static_cast<std::uint32_t>(std::floor(p));
  const std::uint32_t consumed =
      (floor_p > multirate_sinc_half_taps)
          ? std::min<std::uint32_t>(floor_p - multirate_sinc_half_taps, input_count_)
          : 0U;
  if (consumed > 0U) {
    const std::uint32_t remaining = input_count_ - consumed;
    const std::size_t move_floats = static_cast<std::size_t>(remaining) + multirate_sinc_half_taps;
    for (std::uint32_t ch = 0U; ch < channels_; ++ch) {
      std::memmove(buffer_[ch].data(), buffer_[ch].data() + consumed, move_floats * sizeof(float));
    }
    input_count_ = remaining;
    p -= static_cast<double>(consumed);
  }
  phase_ = std::max(static_cast<double>(multirate_sinc_half_taps), p);

  return produced;
}

std::uint32_t MultiRateResampler::MixIntoFrame(AudioFrame* dst_frame, float gain,
                                               std::uint32_t max_out_frames,
                                               bool clip_output) noexcept {
  if (dst_frame == nullptr || max_out_frames == 0U) {
    return 0U;
  }
  const std::uint32_t want = std::min(max_out_frames, xaudio_frame_samples);
  std::array<float*, xaudio_channels> scratch_ptrs{};
  for (std::uint32_t ch = 0U; ch < channels_; ++ch) {
    scratch_ptrs[ch] = scratch_mix_out_[ch].data();
  }

  const std::uint32_t produced = ProcessPlanar(scratch_ptrs.data(), channels_, want);
  if (produced == 0U || !std::isfinite(gain) || gain == 0.0F) {
    return produced;
  }

  const auto n = static_cast<vDSP_Length>(produced);
  const float clip_min = clip_min_sample;
  const float clip_max = clip_max_sample;

  if (channels_ == 1U) {
    vDSP_vsma(scratch_mix_out_[0U].data(), 1, &gain, dst_frame->ChannelData(0U), 1,
              dst_frame->ChannelData(0U), 1, n);
    vDSP_vsma(scratch_mix_out_[0U].data(), 1, &gain, dst_frame->ChannelData(1U), 1,
              dst_frame->ChannelData(1U), 1, n);
    if (clip_output) {
      vDSP_vclip(dst_frame->ChannelData(0U), 1, &clip_min, &clip_max, dst_frame->ChannelData(0U), 1,
                 n);
      vDSP_vclip(dst_frame->ChannelData(1U), 1, &clip_min, &clip_max, dst_frame->ChannelData(1U), 1,
                 n);
    }
  } else {
    for (std::uint32_t ch = 0U; ch < channels_; ++ch) {
      float* dst = dst_frame->ChannelData(ch);
      vDSP_vsma(scratch_mix_out_[ch].data(), 1, &gain, dst, 1, dst, 1, n);
      if (clip_output) {
        vDSP_vclip(dst, 1, &clip_min, &clip_max, dst, 1, n);
      }
    }
  }
  return produced;
}

}  // namespace xello::apu
