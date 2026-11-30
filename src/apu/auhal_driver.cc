// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/auhal_driver.h"

#include "xmetal/base/logging.h"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <os/object.h>
#include <os/workgroup.h>
#include <vector>

namespace xmetal::apu {

static_assert(sizeof(os_workgroup_join_token_s) <= sizeof(WorkgroupJoinToken::storage),
              "WorkgroupJoinToken storage too small for os_workgroup_join_token_s");
static_assert(alignof(os_workgroup_join_token_s) <= alignof(WorkgroupJoinToken),
              "WorkgroupJoinToken alignment insufficient for os_workgroup_join_token_s");

struct AuhalDriver::CoreAudioHandles {
  AudioComponentInstance audio_unit = nullptr;
  AudioDeviceID device_id = kAudioObjectUnknown;
  bool unit_initialized = false;
  bool unit_started = false;
};

struct AuhalRenderTrampoline {
  // Pure C CoreAudio AUHAL IOProc render callback:
  // ZERO heap allocations, ZERO mutexes, ZERO logging, ZERO syscalls, ZERO Obj-C/Swift.
  static OSStatus Callback(void* in_ref_con, AudioUnitRenderActionFlags* io_action_flags,
                           const AudioTimeStamp* /*in_time_stamp*/, UInt32 /*in_bus_number*/,
                           UInt32 in_number_frames, AudioBufferList* io_data) noexcept {
    auto* driver = static_cast<AuhalDriver*>(in_ref_con);
    if (driver == nullptr || io_data == nullptr || io_data->mNumberBuffers == 0U) {
      return noErr;
    }

    const std::uint32_t out_channels = driver->output_channels_;
    if (io_data->mNumberBuffers == 1U) {
      AudioBuffer& buf = io_data->mBuffers[0];
      if (buf.mData == nullptr) {
        return noErr;
      }
      const std::uint32_t buf_channels = (buf.mNumberChannels != 0U)
                                             ? static_cast<std::uint32_t>(buf.mNumberChannels)
                                             : out_channels;
      driver->RenderInternal(static_cast<float*>(buf.mData),
                             static_cast<std::uint32_t>(in_number_frames), buf_channels);
    } else {
      // Non-interleaved AudioBufferList path (deinterleave from pre-allocated scratch, 0 allocs).
      const std::uint32_t num_buffers = std::min<std::uint32_t>(
          static_cast<std::uint32_t>(io_data->mNumberBuffers), xaudio_channels);
      std::uint32_t offset = 0U;
      while (offset < static_cast<std::uint32_t>(in_number_frames)) {
        const std::uint32_t chunk = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(in_number_frames) - offset, mixer_max_block_frames);
        driver->RenderInternal(driver->rt_scratch_interleaved_.data(), chunk, num_buffers);
        for (std::uint32_t ch = 0U; ch < num_buffers; ++ch) {
          auto* dst = static_cast<float*>(io_data->mBuffers[ch].mData);
          if (dst == nullptr) {
            continue;
          }
          for (std::uint32_t i = 0U; i < chunk; ++i) {
            dst[offset + i] =
                driver->rt_scratch_interleaved_[(static_cast<std::size_t>(i) * num_buffers) + ch];
          }
        }
        offset += chunk;
      }
    }

    if (io_action_flags != nullptr && driver->IsMuted()) {
      *io_action_flags |= kAudioUnitRenderAction_OutputIsSilence;
    }
    return noErr;
  }
};

namespace {

[[nodiscard]] std::uint32_t QueryDeviceOutputChannelCount(AudioDeviceID device_id) {
  AudioObjectPropertyAddress addr{
      .mSelector = kAudioDevicePropertyStreamConfiguration,
      .mScope = kAudioDevicePropertyScopeOutput,
      .mElement = kAudioObjectPropertyElementMain,
  };
  UInt32 data_size = 0U;
  if (AudioObjectGetPropertyDataSize(device_id, &addr, 0U, nullptr, &data_size) != noErr ||
      data_size < sizeof(AudioBufferList)) {
    return 2U;
  }

  std::vector<std::byte> storage(data_size);
  auto* abl = reinterpret_cast<AudioBufferList*>(storage.data());
  if (AudioObjectGetPropertyData(device_id, &addr, 0U, nullptr, &data_size, abl) != noErr) {
    return 2U;
  }

  std::uint32_t total_channels = 0U;
  for (UInt32 i = 0U; i < abl->mNumberBuffers; ++i) {
    total_channels += static_cast<std::uint32_t>(abl->mBuffers[i].mNumberChannels);
  }
  return (total_channels >= 2U) ? total_channels : 2U;
}

[[nodiscard]] std::uint32_t QueryDeviceUInt32Property(AudioDeviceID device_id,
                                                      AudioObjectPropertySelector selector,
                                                      AudioObjectPropertyScope scope,
                                                      std::uint32_t fallback) noexcept {
  AudioObjectPropertyAddress addr{
      .mSelector = selector,
      .mScope = scope,
      .mElement = kAudioObjectPropertyElementMain,
  };
  UInt32 value = 0U;
  UInt32 size = sizeof(value);
  if (AudioObjectGetPropertyData(device_id, &addr, 0U, nullptr, &size, &value) != noErr) {
    return fallback;
  }
  return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::uint32_t ConfigureBufferFrameSize(AudioDeviceID device_id,
                                                     std::uint32_t requested_frames) noexcept {
  std::uint32_t target =
      std::clamp(requested_frames, min_auhal_buffer_frames, max_auhal_buffer_frames);

  AudioObjectPropertyAddress range_addr{
      .mSelector = kAudioDevicePropertyBufferFrameSizeRange,
      .mScope = kAudioDevicePropertyScopeOutput,
      .mElement = kAudioObjectPropertyElementMain,
  };
  AudioValueRange range{};
  UInt32 range_size = sizeof(range);
  if (AudioObjectGetPropertyData(device_id, &range_addr, 0U, nullptr, &range_size, &range) ==
          noErr &&
      range.mMaximum >= range.mMinimum && range.mMaximum > 0.0) {
    const auto min_hw = static_cast<std::uint32_t>(std::ceil(range.mMinimum));
    const auto max_hw = static_cast<std::uint32_t>(std::floor(range.mMaximum));
    target = std::clamp(target, min_hw, max_hw);
  }

  AudioObjectPropertyAddress size_addr{
      .mSelector = kAudioDevicePropertyBufferFrameSize,
      .mScope = kAudioDevicePropertyScopeOutput,
      .mElement = kAudioObjectPropertyElementMain,
  };
  UInt32 set_val = target;
  (void)AudioObjectSetPropertyData(device_id, &size_addr, 0U, nullptr, sizeof(set_val), &set_val);

  const std::uint32_t actual = QueryDeviceUInt32Property(
      device_id, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput, target);
  return (actual > 0U) ? actual : target;
}

[[nodiscard]] os_workgroup_t QueryAudioWorkgroup(AudioComponentInstance audio_unit,
                                                 AudioDeviceID device_id) noexcept {
  os_workgroup_t wg = nullptr;
  if (audio_unit != nullptr) {
    auto wg_size = static_cast<UInt32>(sizeof(os_workgroup_t));
    if (AudioUnitGetProperty(audio_unit, kAudioOutputUnitProperty_OSWorkgroup,
                             kAudioUnitScope_Global, 0U, static_cast<void*>(&wg),
                             &wg_size) == noErr &&
        wg != nullptr) {
      return wg;
    }
  }

  if (device_id != kAudioObjectUnknown) {
    AudioObjectPropertyAddress wg_addr{
        .mSelector = kAudioDevicePropertyIOThreadOSWorkgroup,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    auto wg_size = static_cast<UInt32>(sizeof(os_workgroup_t));
    if (AudioObjectGetPropertyData(device_id, &wg_addr, 0U, nullptr, &wg_size,
                                   static_cast<void*>(&wg)) == noErr &&
        wg != nullptr) {
      return wg;
    }
  }
  return nullptr;
}

}  // namespace

AuhalDriver::AuhalDriver(SpscAudioRingBuffer* ring_buffer) noexcept : ring_buffer_(ring_buffer) {}

AuhalDriver::~AuhalDriver() {
  Stop();
}

bool AuhalDriver::Start(const AuhalDriverConfig& config) {
  if (running_.load(std::memory_order_acquire)) {
    Stop();
  }

  sample_rate_hz_ = (config.sample_rate_hz > 0U) ? config.sample_rate_hz : xaudio_sample_rate_hz;
  muted_.store(config.mute, std::memory_order_release);
  force_stereo_.store(config.force_stereo, std::memory_order_release);
  master_gain_.store(config.master_gain, std::memory_order_release);
  frames_rendered_.store(0U, std::memory_order_relaxed);
  render_callbacks_.store(0U, std::memory_order_relaxed);
  last_resample_ratio_.store(1.0, std::memory_order_relaxed);
  mixer_.Reset();

  if (config.headless_only) {
    return StartHeadless(config);
  }

  if (TryStartHardware(config)) {
    headless_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    return true;
  }

  XMETAL_LOG_WARN(xmetal::base::LogCategory::kApu,
                  "AuhalDriver: CoreAudio hardware unavailable; falling back to headless mode");
  return StartHeadless(config);
}

bool AuhalDriver::StartHeadless(const AuhalDriverConfig& config) {
  if (running_.load(std::memory_order_acquire)) {
    Stop();
  }

  sample_rate_hz_ = (config.sample_rate_hz > 0U) ? config.sample_rate_hz : xaudio_sample_rate_hz;
  hardware_buffer_frames_ =
      std::clamp(config.requested_buffer_frames, min_auhal_buffer_frames, max_auhal_buffer_frames);
  output_channels_ = config.force_stereo ? 2U : xaudio_channels;
  device_latency_frames_ = 0U;
  device_safety_offset_frames_ = 0U;

  muted_.store(config.mute, std::memory_order_release);
  force_stereo_.store(config.force_stereo, std::memory_order_release);
  master_gain_.store(config.master_gain, std::memory_order_release);
  frames_rendered_.store(0U, std::memory_order_relaxed);
  render_callbacks_.store(0U, std::memory_order_relaxed);
  last_resample_ratio_.store(1.0, std::memory_order_relaxed);
  mixer_.Reset();

  headless_.store(true, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  return true;
}

void AuhalDriver::Stop() noexcept {
  running_.store(false, std::memory_order_release);
  TeardownHardware();
  headless_.store(false, std::memory_order_release);
}

bool AuhalDriver::TryStartHardware(const AuhalDriverConfig& config) {
  // 1. Locate default system audio output device.
  AudioObjectPropertyAddress default_dev_addr{
      .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
      .mScope = kAudioObjectPropertyScopeGlobal,
      .mElement = kAudioObjectPropertyElementMain,
  };
  AudioDeviceID device_id = kAudioObjectUnknown;
  UInt32 dev_size = sizeof(device_id);
  if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &default_dev_addr, 0U, nullptr,
                                 &dev_size, &device_id) != noErr ||
      device_id == kAudioObjectUnknown) {
    return false;
  }

  // 2. Find & instantiate Apple AUHAL (kAudioUnitSubType_HALOutput).
  AudioComponentDescription desc{};
  desc.componentType = kAudioUnitType_Output;
  desc.componentSubType = kAudioUnitSubType_HALOutput;
  desc.componentManufacturer = kAudioUnitManufacturer_Apple;

  AudioComponent component = AudioComponentFindNext(nullptr, &desc);
  if (component == nullptr) {
    return false;
  }

  auto* handles = new (std::nothrow) CoreAudioHandles{};
  if (handles == nullptr) {
    return false;
  }
  handles->device_id = device_id;
  hw_ = handles;

  if (AudioComponentInstanceNew(component, &handles->audio_unit) != noErr ||
      handles->audio_unit == nullptr) {
    TeardownHardware();
    return false;
  }

  // 3. Enable output (bus 0) and disable input (bus 1).
  UInt32 enable_output = 1U;
  UInt32 disable_input = 0U;
  if (AudioUnitSetProperty(handles->audio_unit, kAudioOutputUnitProperty_EnableIO,
                           kAudioUnitScope_Output, 0U, &enable_output,
                           sizeof(enable_output)) != noErr ||
      AudioUnitSetProperty(handles->audio_unit, kAudioOutputUnitProperty_EnableIO,
                           kAudioUnitScope_Input, 1U, &disable_input,
                           sizeof(disable_input)) != noErr) {
    TeardownHardware();
    return false;
  }

  // 4. Bind default output device.
  if (AudioUnitSetProperty(handles->audio_unit, kAudioOutputUnitProperty_CurrentDevice,
                           kAudioUnitScope_Global, 0U, &device_id, sizeof(device_id)) != noErr) {
    TeardownHardware();
    return false;
  }

  // 5. Request 128-256 frame hardware buffer (2.67-5.33 ms @ 48 kHz) and query latencies.
  hardware_buffer_frames_ = ConfigureBufferFrameSize(device_id, config.requested_buffer_frames);
  device_latency_frames_ = QueryDeviceUInt32Property(device_id, kAudioDevicePropertyLatency,
                                                     kAudioDevicePropertyScopeOutput, 0U);
  device_safety_offset_frames_ = QueryDeviceUInt32Property(
      device_id, kAudioDevicePropertySafetyOffset, kAudioDevicePropertyScopeOutput, 0U);

  // 6. Select 5.1 only when hardware supports >= 6 channels and force_stereo is false.
  const std::uint32_t hw_channels = QueryDeviceOutputChannelCount(device_id);
  output_channels_ =
      (!config.force_stereo && hw_channels >= xaudio_channels) ? xaudio_channels : 2U;

  // 7. Configure 48 kHz interleaved float32 stream format on input scope of bus 0.
  AudioStreamBasicDescription asbd{};
  asbd.mSampleRate = static_cast<Float64>(sample_rate_hz_);
  asbd.mFormatID = kAudioFormatLinearPCM;
  asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  asbd.mFramesPerPacket = 1U;
  asbd.mChannelsPerFrame = output_channels_;
  asbd.mBitsPerChannel = 32U;
  asbd.mBytesPerFrame = output_channels_ * static_cast<UInt32>(sizeof(float));
  asbd.mBytesPerPacket = asbd.mBytesPerFrame;

  if (AudioUnitSetProperty(handles->audio_unit, kAudioUnitProperty_StreamFormat,
                           kAudioUnitScope_Input, 0U, &asbd, sizeof(asbd)) != noErr) {
    TeardownHardware();
    return false;
  }

  // 8. Install pure C static render callback.
  AURenderCallbackStruct cb{};
  cb.inputProc = &AuhalRenderTrampoline::Callback;
  cb.inputProcRefCon = this;
  if (AudioUnitSetProperty(handles->audio_unit, kAudioUnitProperty_SetRenderCallback,
                           kAudioUnitScope_Input, 0U, &cb, sizeof(cb)) != noErr) {
    TeardownHardware();
    return false;
  }

  // 9. Initialize AudioUnit, query hardware os_workgroup_t, and start real-time IO!
  if (AudioUnitInitialize(handles->audio_unit) != noErr) {
    TeardownHardware();
    return false;
  }
  handles->unit_initialized = true;

  os_workgroup_t wg = QueryAudioWorkgroup(handles->audio_unit, device_id);
  if (wg != nullptr) {
    device_workgroup_ = static_cast<void*>(wg);
  }

  if (AudioOutputUnitStart(handles->audio_unit) != noErr) {
    TeardownHardware();
    return false;
  }
  handles->unit_started = true;

  XMETAL_LOG_INFO(xmetal::base::LogCategory::kApu,
                  "AuhalDriver started: {} Hz, {} ch, hw_buf={} frames ({:.2f} ms), workgroup={}",
                  sample_rate_hz_, output_channels_, hardware_buffer_frames_,
                  hardware_buffer_latency_ms(), (device_workgroup_ != nullptr) ? "yes" : "no");
  return true;
}

void AuhalDriver::TeardownHardware() noexcept {
  if (hw_ != nullptr) {
    if (hw_->unit_started && hw_->audio_unit != nullptr) {
      (void)AudioOutputUnitStop(hw_->audio_unit);
      hw_->unit_started = false;
    }
    if (hw_->unit_initialized && hw_->audio_unit != nullptr) {
      (void)AudioUnitUninitialize(hw_->audio_unit);
      hw_->unit_initialized = false;
    }
    if (hw_->audio_unit != nullptr) {
      (void)AudioComponentInstanceDispose(hw_->audio_unit);
      hw_->audio_unit = nullptr;
    }
    delete hw_;
    hw_ = nullptr;
  }

  if (device_workgroup_ != nullptr) {
    os_release(device_workgroup_);
    device_workgroup_ = nullptr;
  }
}

void AuhalDriver::RenderInternal(float* out_interleaved, std::uint32_t frame_count,
                                 std::uint32_t out_channels) noexcept {
  if (out_interleaved == nullptr || frame_count == 0U || out_channels == 0U) {
    return;
  }

  if (ring_buffer_ == nullptr) {
    std::memset(out_interleaved, 0,
                static_cast<std::size_t>(frame_count) * out_channels * sizeof(float));
    frames_rendered_.fetch_add(frame_count, std::memory_order_relaxed);
    render_callbacks_.fetch_add(1U, std::memory_order_relaxed);
    return;
  }

  const std::uint32_t queued = ring_buffer_->QueuedFrames();
  const std::uint32_t max_q = ring_buffer_->max_queued_frames();
  const double ratio = mixer_.UpdateDriftRatio(queued, max_q);
  last_resample_ratio_.store(ratio, std::memory_order_relaxed);

  const std::uint32_t needed = mixer_.RequiredInputFramesFor(frame_count, ratio);
  while (mixer_.ReservoirAvailableFrames() < needed) {
    (void)ring_buffer_->PopOrFadeOut(&rt_pop_frame_);
    mixer_.PushReservoirFrame(rt_pop_frame_);
  }

  MixerConfig cfg{};
  cfg.force_stereo = force_stereo_.load(std::memory_order_relaxed) || (out_channels <= 2U);
  cfg.mute = muted_.load(std::memory_order_relaxed);
  cfg.master_gain = master_gain_.load(std::memory_order_relaxed);
  cfg.output_channels = out_channels;

  mixer_.RenderFromReservoir(out_interleaved, frame_count, cfg, ratio);

  frames_rendered_.fetch_add(frame_count, std::memory_order_relaxed);
  render_callbacks_.fetch_add(1U, std::memory_order_relaxed);
}

void AuhalDriver::RenderForTest(float* out_interleaved, std::uint32_t frame_count) noexcept {
  RenderInternal(out_interleaved, frame_count, output_channels_);
}

bool AuhalDriver::InvokeRenderCallbackForTest(float* const* buffer_ptrs, std::uint32_t buffer_count,
                                              std::uint32_t channels_per_buffer,
                                              std::uint32_t frame_count) noexcept {
  if (buffer_ptrs == nullptr || buffer_count == 0U || buffer_count > xaudio_channels) {
    return false;
  }
  alignas(AudioBufferList)
      std::array<std::byte, sizeof(AudioBufferList) + (sizeof(AudioBuffer) * xaudio_channels)>
          abl_storage{};
  auto* abl = reinterpret_cast<AudioBufferList*>(abl_storage.data());
  abl->mNumberBuffers = buffer_count;
  for (std::uint32_t i = 0U; i < buffer_count; ++i) {
    abl->mBuffers[i].mNumberChannels = channels_per_buffer;
    abl->mBuffers[i].mDataByteSize =
        frame_count * channels_per_buffer * static_cast<std::uint32_t>(sizeof(float));
    abl->mBuffers[i].mData = buffer_ptrs[i];
  }
  AudioUnitRenderActionFlags flags = 0U;
  const AudioTimeStamp ts{};
  (void)AuhalRenderTrampoline::Callback(this, &flags, &ts, 0U, frame_count, abl);
  return (flags & kAudioUnitRenderAction_OutputIsSilence) != 0U;
}

bool AuhalDriver::JoinDeviceWorkgroup(WorkgroupJoinToken* out_token) const noexcept {
  if (out_token == nullptr) {
    return false;
  }
  out_token->joined = false;
  if (device_workgroup_ == nullptr) {
    return false;
  }
  auto* token_ptr = reinterpret_cast<os_workgroup_join_token_t>(out_token->storage.data());
  std::memset(token_ptr, 0, sizeof(os_workgroup_join_token_s));
  const int err = os_workgroup_join(static_cast<os_workgroup_t>(device_workgroup_), token_ptr);
  if (err == 0) {
    out_token->joined = true;
    return true;
  }
  return false;
}

void AuhalDriver::LeaveDeviceWorkgroup(WorkgroupJoinToken* token) const noexcept {
  if (token == nullptr || !token->joined || device_workgroup_ == nullptr) {
    return;
  }
  auto* token_ptr = reinterpret_cast<os_workgroup_join_token_t>(token->storage.data());
  os_workgroup_leave(static_cast<os_workgroup_t>(device_workgroup_), token_ptr);
  token->joined = false;
}

double AuhalDriver::hardware_buffer_latency_ms() const noexcept {
  const auto rate =
      static_cast<double>((sample_rate_hz_ > 0U) ? sample_rate_hz_ : xaudio_sample_rate_hz);
  return (static_cast<double>(hardware_buffer_frames_) * 1000.0) / rate;
}

double AuhalDriver::effective_latency_ms() const noexcept {
  const auto rate =
      static_cast<double>((sample_rate_hz_ > 0U) ? sample_rate_hz_ : xaudio_sample_rate_hz);
  const std::uint32_t queued_frames = (ring_buffer_ != nullptr) ? ring_buffer_->QueuedFrames() : 0U;
  // Cap effective queued frames reported during transient burst check to actual queued samples.
  const double total_samples =
      static_cast<double>(hardware_buffer_frames_) +
      (static_cast<double>(queued_frames) * static_cast<double>(xaudio_frame_samples));
  return (total_samples * 1000.0) / rate;
}

}  // namespace xmetal::apu
