// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/auhal_driver.h"

#include "xello/base/logging.h"

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <dispatch/dispatch.h>
#include <new>
#include <os/object.h>
#include <os/workgroup.h>
#include <vector>

namespace xello::apu {

static_assert(sizeof(os_workgroup_join_token_s) <= sizeof(WorkgroupJoinToken::storage),
              "WorkgroupJoinToken storage too small for os_workgroup_join_token_s");
static_assert(alignof(os_workgroup_join_token_s) <= alignof(WorkgroupJoinToken),
              "WorkgroupJoinToken alignment insufficient for os_workgroup_join_token_s");

struct AuhalDriver::CoreAudioHandles {
  AudioComponentInstance audio_unit = nullptr;
  AudioDeviceID device_id = kAudioObjectUnknown;
  UInt32 saved_buffer_frame_size = 0U;
  bool buffer_frame_size_modified = false;
  bool unit_initialized = false;
  bool unit_started = false;
  bool nominal_rate_listener_installed = false;
  bool stream_cfg_listener_installed = false;
  bool device_alive_listener_installed = false;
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

    const std::uint32_t out_channels = driver->output_channels_.load(std::memory_order_relaxed);
    if (io_data->mNumberBuffers == 1U) {
      AudioBuffer& buf = io_data->mBuffers[0];
      if (buf.mData == nullptr) {
        return noErr;
      }
      const std::uint32_t buf_channels = (buf.mNumberChannels != 0U)
                                             ? static_cast<std::uint32_t>(buf.mNumberChannels)
                                             : out_channels;
      if (buf_channels == 0U) {
        return noErr;
      }

      auto total_frames = static_cast<std::uint32_t>(in_number_frames);
      if (buf.mDataByteSize > 0U) {
        const std::size_t frame_bytes = static_cast<std::size_t>(buf_channels) * sizeof(float);
        const auto max_frames =
            static_cast<std::uint32_t>(static_cast<std::size_t>(buf.mDataByteSize) / frame_bytes);
        total_frames = std::min(total_frames, max_frames);
      }

      auto* base_dst = static_cast<float*>(buf.mData);
      std::uint32_t offset = 0U;
      while (offset < total_frames) {
        const std::uint32_t chunk =
            std::min<std::uint32_t>(total_frames - offset, mixer_max_block_frames);
        driver->RenderChunkInternal(base_dst + (static_cast<std::size_t>(offset) * buf_channels),
                                    chunk, buf_channels);
        offset += chunk;
      }
    } else {
      // Non-interleaved AudioBufferList path (deinterleave from pre-allocated scratch, 0 allocs).
      const auto total_buffers = static_cast<std::uint32_t>(io_data->mNumberBuffers);
      const std::uint32_t num_buffers =
          std::min<std::uint32_t>(total_buffers, max_mixer_output_channels);
      const auto total_frames = static_cast<std::uint32_t>(in_number_frames);

      std::uint32_t offset = 0U;
      while (offset < total_frames) {
        const std::uint32_t chunk =
            std::min<std::uint32_t>(total_frames - offset, mixer_max_block_frames);
        driver->RenderChunkInternal(driver->rt_scratch_interleaved_.data(), chunk, num_buffers);
        for (std::uint32_t ch = 0U; ch < num_buffers; ++ch) {
          AudioBuffer& ch_buf = io_data->mBuffers[ch];
          auto* dst = static_cast<float*>(ch_buf.mData);
          if (dst == nullptr) {
            continue;
          }
          std::uint32_t write_count = chunk;
          if (ch_buf.mDataByteSize > 0U) {
            const auto cap_frames = static_cast<std::uint32_t>(
                static_cast<std::size_t>(ch_buf.mDataByteSize) / sizeof(float));
            if (offset >= cap_frames) {
              continue;
            }
            write_count = std::min<std::uint32_t>(write_count, cap_frames - offset);
          }
          for (std::uint32_t i = 0U; i < write_count; ++i) {
            dst[offset + i] =
                driver->rt_scratch_interleaved_[(static_cast<std::size_t>(i) * num_buffers) + ch];
          }
        }
        offset += chunk;
      }

      // Zero any excess planar output channels beyond max_mixer_output_channels.
      for (std::uint32_t ch = num_buffers; ch < total_buffers; ++ch) {
        AudioBuffer& ch_buf = io_data->mBuffers[ch];
        if (ch_buf.mData != nullptr) {
          const std::size_t requested_bytes =
              static_cast<std::size_t>(total_frames) * sizeof(float);
          const std::size_t zero_bytes =
              (ch_buf.mDataByteSize > 0U)
                  ? std::min<std::size_t>(requested_bytes, ch_buf.mDataByteSize)
                  : requested_bytes;
          std::memset(ch_buf.mData, 0, zero_bytes);
        }
      }
    }

    driver->render_callbacks_.fetch_add(1U, std::memory_order_relaxed);
    if (io_action_flags != nullptr && driver->IsMuted()) {
      *io_action_flags |= kAudioUnitRenderAction_OutputIsSilence;
    }
    return noErr;
  }

  static OSStatus DefaultDeviceListener(AudioObjectID /*in_object_id*/,
                                        UInt32 /*in_number_addresses*/,
                                        const AudioObjectPropertyAddress* /*in_addresses*/,
                                        void* in_client_data) noexcept {
    auto* driver = static_cast<AuhalDriver*>(in_client_data);
    if (driver != nullptr) {
      driver->EnqueueReconfigureFromListener(/*force_reconfig=*/false);
    }
    return noErr;
  }

  static OSStatus DevicePropertyListener(AudioObjectID /*in_object_id*/,
                                         UInt32 /*in_number_addresses*/,
                                         const AudioObjectPropertyAddress* /*in_addresses*/,
                                         void* in_client_data) noexcept {
    auto* driver = static_cast<AuhalDriver*>(in_client_data);
    if (driver != nullptr) {
      driver->EnqueueReconfigureFromListener(/*force_reconfig=*/true);
    }
    return noErr;
  }

  static void HotplugWorkerThunk(void* context) noexcept {
    auto* driver = static_cast<AuhalDriver*>(context);
    if (driver != nullptr) {
      driver->DrainHotplugWorker();
    }
  }

  static void NoopDrainThunk(void* /*context*/) noexcept {}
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
                                                     std::uint32_t requested_frames,
                                                     UInt32* out_previous_size,
                                                     bool* out_modified) noexcept {
  if (out_previous_size != nullptr) {
    *out_previous_size = 0U;
  }
  if (out_modified != nullptr) {
    *out_modified = false;
  }

  const std::uint32_t previous = QueryDeviceUInt32Property(
      device_id, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput, 0U);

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

  if (previous == 0U || previous != target) {
    AudioObjectPropertyAddress size_addr{
        .mSelector = kAudioDevicePropertyBufferFrameSize,
        .mScope = kAudioDevicePropertyScopeOutput,
        .mElement = kAudioObjectPropertyElementMain,
    };
    UInt32 set_val = target;
    if (AudioObjectSetPropertyData(device_id, &size_addr, 0U, nullptr, sizeof(set_val), &set_val) ==
            noErr &&
        previous > 0U && previous != target) {
      if (out_previous_size != nullptr) {
        *out_previous_size = static_cast<UInt32>(previous);
      }
      if (out_modified != nullptr) {
        *out_modified = true;
      }
    }
  }

  const std::uint32_t actual = QueryDeviceUInt32Property(
      device_id, kAudioDevicePropertyBufferFrameSize, kAudioDevicePropertyScopeOutput, target);
  return (actual > 0U) ? actual : target;
}

void RestoreBufferFrameSize(AudioDeviceID device_id, UInt32 saved_size) noexcept {
  if (device_id == kAudioObjectUnknown || saved_size == 0U) {
    return;
  }
  AudioObjectPropertyAddress size_addr{
      .mSelector = kAudioDevicePropertyBufferFrameSize,
      .mScope = kAudioDevicePropertyScopeOutput,
      .mElement = kAudioObjectPropertyElementMain,
  };
  (void)AudioObjectSetPropertyData(device_id, &size_addr, 0U, nullptr, sizeof(saved_size),
                                   &saved_size);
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
  dispatch_queue_t q = nullptr;
  {
    std::scoped_lock lock(hotplug_inflight_mutex_);
    q = static_cast<dispatch_queue_t>(hotplug_queue_);
    hotplug_queue_ = nullptr;
  }
  if (q != nullptr) {
    dispatch_sync_f(q, nullptr, &AuhalRenderTrampoline::NoopDrainThunk);
    dispatch_release(q);
  }
}

bool AuhalDriver::Start(const AuhalDriverConfig& config) {
  if (running_.load(std::memory_order_acquire)) {
    Stop();
  }

  sample_rate_hz_.store(
      (config.sample_rate_hz > 0U) ? config.sample_rate_hz : xaudio_sample_rate_hz,
      std::memory_order_release);
  muted_.store(config.mute, std::memory_order_release);
  force_stereo_.store(config.force_stereo, std::memory_order_release);
  startup_preroll_frames_.store(config.startup_preroll_frames, std::memory_order_release);
  master_gain_.store(config.master_gain, std::memory_order_release);
  frames_rendered_.store(0U, std::memory_order_relaxed);
  render_callbacks_.store(0U, std::memory_order_relaxed);
  last_resample_ratio_.store(1.0, std::memory_order_relaxed);
  device_epoch_.fetch_add(1U, std::memory_order_acq_rel);
  ResetConsumerStreamState();

  if (config.headless_only) {
    return StartHeadless(config);
  }

  hotplug_stopping_.store(false, std::memory_order_release);
  bool hw_started = false;
  {
    std::scoped_lock lock(hw_lifecycle_mutex_);
    last_config_ = config;
    hw_started = TryStartHardwareLocked(config);
  }

  if (hw_started) {
    headless_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    InstallDefaultDeviceListener();
    return true;
  }

  XELLO_LOG_WARN(xello::base::LogCategory::kApu,
                 "AuhalDriver: CoreAudio hardware unavailable; falling back to headless mode");
  const bool headless_ok = StartHeadless(config);
  if (headless_ok) {
    hotplug_stopping_.store(false, std::memory_order_release);
    {
      std::scoped_lock lock(hw_lifecycle_mutex_);
      last_config_ = config;
    }
    InstallDefaultDeviceListener();
  }
  return headless_ok;
}

bool AuhalDriver::StartHeadless(const AuhalDriverConfig& config) {
  if (running_.load(std::memory_order_acquire)) {
    Stop();
  }

  sample_rate_hz_.store(
      (config.sample_rate_hz > 0U) ? config.sample_rate_hz : xaudio_sample_rate_hz,
      std::memory_order_release);
  hardware_buffer_frames_.store(
      std::clamp(config.requested_buffer_frames, min_auhal_buffer_frames, max_auhal_buffer_frames),
      std::memory_order_release);
  output_channels_.store(config.force_stereo ? 2U : xaudio_channels, std::memory_order_release);
  device_latency_frames_.store(0U, std::memory_order_release);
  device_safety_offset_frames_.store(0U, std::memory_order_release);

  muted_.store(config.mute, std::memory_order_release);
  force_stereo_.store(config.force_stereo, std::memory_order_release);
  startup_preroll_frames_.store(config.startup_preroll_frames, std::memory_order_release);
  master_gain_.store(config.master_gain, std::memory_order_release);
  frames_rendered_.store(0U, std::memory_order_relaxed);
  render_callbacks_.store(0U, std::memory_order_relaxed);
  last_resample_ratio_.store(1.0, std::memory_order_relaxed);
  device_epoch_.fetch_add(1U, std::memory_order_acq_rel);
  ResetConsumerStreamState();

  headless_.store(true, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  return true;
}

void AuhalDriver::Stop() noexcept {
  hotplug_stopping_.store(true, std::memory_order_release);
  running_.store(false, std::memory_order_release);
  RemoveDefaultDeviceListener();
  {
    std::scoped_lock lock(hw_lifecycle_mutex_);
    TeardownHardwareLocked();
  }
  // Ensure any listener invocation that raced right before per-device listener removal has exited.
  {
    std::unique_lock lock(hotplug_inflight_mutex_);
    hotplug_inflight_cv_.wait(lock, [this]() { return hotplug_callbacks_in_flight_ == 0U; });
  }
  headless_.store(false, std::memory_order_release);
}

void AuhalDriver::EnsureHotplugQueueLocked() noexcept {
  if (hotplug_queue_ == nullptr) {
    dispatch_queue_t q = dispatch_queue_create("com.xello.auhal.hotplug", DISPATCH_QUEUE_SERIAL);
    hotplug_queue_ = static_cast<void*>(q);
  }
}

void AuhalDriver::InstallDefaultDeviceListener() noexcept {
  {
    std::scoped_lock lock(hotplug_inflight_mutex_);
    EnsureHotplugQueueLocked();
  }
  if (hotplug_listener_installed_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  AudioObjectPropertyAddress default_dev_addr{
      .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
      .mScope = kAudioObjectPropertyScopeGlobal,
      .mElement = kAudioObjectPropertyElementMain,
  };
  if (AudioObjectAddPropertyListener(kAudioObjectSystemObject, &default_dev_addr,
                                     &AuhalRenderTrampoline::DefaultDeviceListener,
                                     this) != noErr) {
    hotplug_listener_installed_.store(false, std::memory_order_release);
  }
}

void AuhalDriver::RemoveDefaultDeviceListener() noexcept {
  if (hotplug_listener_installed_.exchange(false, std::memory_order_acq_rel)) {
    AudioObjectPropertyAddress default_dev_addr{
        .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    (void)AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &default_dev_addr,
                                            &AuhalRenderTrampoline::DefaultDeviceListener, this);
  }
  // Wait for any queued or in-flight serial hotplug worker task to drain before tearing down.
  std::unique_lock lock(hotplug_inflight_mutex_);
  hotplug_reconfig_pending_ = false;
  hotplug_force_reconfig_ = false;
  hotplug_inflight_cv_.wait(lock, [this]() { return hotplug_callbacks_in_flight_ == 0U; });
}

void AuhalDriver::EnqueueReconfigureFromListener(bool force_reconfig) noexcept {
  if (hotplug_stopping_.load(std::memory_order_acquire) ||
      !running_.load(std::memory_order_acquire)) {
    return;
  }
  dispatch_queue_t q = nullptr;
  bool should_dispatch = false;
  {
    std::scoped_lock lock(hotplug_inflight_mutex_);
    if (hotplug_stopping_.load(std::memory_order_acquire) ||
        !running_.load(std::memory_order_acquire)) {
      return;
    }
    EnsureHotplugQueueLocked();
    q = static_cast<dispatch_queue_t>(hotplug_queue_);
    if (q == nullptr) {
      return;
    }
    hotplug_reconfig_pending_ = true;
    if (force_reconfig) {
      hotplug_force_reconfig_ = true;
    }
    if (!hotplug_worker_scheduled_) {
      hotplug_worker_scheduled_ = true;
      ++hotplug_callbacks_in_flight_;
      should_dispatch = true;
    }
  }
  if (should_dispatch) {
    // Dispatch asynchronously onto our dedicated serial queue so CoreAudio's HAL notification
    // thread is NEVER blocked on AudioOutputUnitStop / AudioComponentInstanceDispose.
    dispatch_async_f(q, this, &AuhalRenderTrampoline::HotplugWorkerThunk);
  }
}

void AuhalDriver::DrainHotplugWorker() noexcept {
  for (;;) {
    bool force_reconfig = false;
    {
      std::scoped_lock lock(hotplug_inflight_mutex_);
      if (!hotplug_reconfig_pending_ || hotplug_stopping_.load(std::memory_order_acquire) ||
          !running_.load(std::memory_order_acquire)) {
        hotplug_reconfig_pending_ = false;
        hotplug_force_reconfig_ = false;
        hotplug_worker_scheduled_ = false;
        if (hotplug_callbacks_in_flight_ > 0U) {
          --hotplug_callbacks_in_flight_;
        }
        hotplug_inflight_cv_.notify_all();
        return;
      }
      hotplug_reconfig_pending_ = false;
      force_reconfig = hotplug_force_reconfig_;
      hotplug_force_reconfig_ = false;
    }
    HandleDefaultDeviceChanged(force_reconfig);
  }
}

void AuhalDriver::HandleDefaultDeviceChanged(bool force_reconfig) noexcept {
  if (hotplug_stopping_.load(std::memory_order_acquire) ||
      !running_.load(std::memory_order_acquire)) {
    return;
  }

  try {
    AudioObjectPropertyAddress default_dev_addr{
        .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    AudioDeviceID new_device_id = kAudioObjectUnknown;
    UInt32 dev_size = sizeof(new_device_id);
    const bool has_new_device =
        AudioObjectGetPropertyData(kAudioObjectSystemObject, &default_dev_addr, 0U, nullptr,
                                   &dev_size, &new_device_id) == noErr &&
        new_device_id != kAudioObjectUnknown;
    const bool device_alive =
        has_new_device &&
        (QueryDeviceUInt32Property(new_device_id, kAudioDevicePropertyDeviceIsAlive,
                                   kAudioObjectPropertyScopeGlobal, 1U) != 0U);

    std::scoped_lock lock(hw_lifecycle_mutex_);
    if (hotplug_stopping_.load(std::memory_order_acquire) ||
        !running_.load(std::memory_order_acquire)) {
      return;
    }
    if (!force_reconfig && device_alive && hw_ != nullptr && hw_->device_id == new_device_id &&
        hw_->unit_started) {
      return;
    }

    TeardownHardwareLocked();
    ResetConsumerStreamState();
    device_epoch_.fetch_add(1U, std::memory_order_acq_rel);

    AuhalDriverConfig reconfig = last_config_;
    reconfig.mute = muted_.load(std::memory_order_acquire);
    reconfig.force_stereo = force_stereo_.load(std::memory_order_acquire);
    reconfig.startup_preroll_frames = startup_preroll_frames_.load(std::memory_order_acquire);
    reconfig.master_gain = master_gain_.load(std::memory_order_acquire);
    reconfig.headless_only = false;

    if (device_alive && TryStartHardwareLocked(reconfig)) {
      headless_.store(false, std::memory_order_release);
      XELLO_LOG_INFO(xello::base::LogCategory::kApu,
                     "AuhalDriver: reconfigured output device id={} (force={})",
                     static_cast<std::uint32_t>(new_device_id), force_reconfig);
    } else {
      headless_.store(true, std::memory_order_release);
      XELLO_LOG_WARN(xello::base::LogCategory::kApu,
                     "AuhalDriver: default output device unavailable after hotplug; falling back "
                     "to headless mode");
    }
  } catch (...) {
    headless_.store(true, std::memory_order_release);
  }
}

void AuhalDriver::InstallDevicePropertyListenersLocked(CoreAudioHandles* handles) noexcept {
  if (handles == nullptr || handles->device_id == kAudioObjectUnknown) {
    return;
  }
  const AudioObjectPropertyAddress rate_addr{
      .mSelector = kAudioDevicePropertyNominalSampleRate,
      .mScope = kAudioObjectPropertyScopeGlobal,
      .mElement = kAudioObjectPropertyElementMain,
  };
  if (AudioObjectAddPropertyListener(handles->device_id, &rate_addr,
                                     &AuhalRenderTrampoline::DevicePropertyListener,
                                     this) == noErr) {
    handles->nominal_rate_listener_installed = true;
  }

  const AudioObjectPropertyAddress stream_addr{
      .mSelector = kAudioDevicePropertyStreamConfiguration,
      .mScope = kAudioDevicePropertyScopeOutput,
      .mElement = kAudioObjectPropertyElementMain,
  };
  if (AudioObjectAddPropertyListener(handles->device_id, &stream_addr,
                                     &AuhalRenderTrampoline::DevicePropertyListener,
                                     this) == noErr) {
    handles->stream_cfg_listener_installed = true;
  }

  const AudioObjectPropertyAddress alive_addr{
      .mSelector = kAudioDevicePropertyDeviceIsAlive,
      .mScope = kAudioObjectPropertyScopeGlobal,
      .mElement = kAudioObjectPropertyElementMain,
  };
  if (AudioObjectAddPropertyListener(handles->device_id, &alive_addr,
                                     &AuhalRenderTrampoline::DevicePropertyListener,
                                     this) == noErr) {
    handles->device_alive_listener_installed = true;
  }
}

void AuhalDriver::RemoveDevicePropertyListenersLocked(CoreAudioHandles* handles) noexcept {
  if (handles == nullptr || handles->device_id == kAudioObjectUnknown) {
    return;
  }
  if (handles->nominal_rate_listener_installed) {
    const AudioObjectPropertyAddress rate_addr{
        .mSelector = kAudioDevicePropertyNominalSampleRate,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    (void)AudioObjectRemovePropertyListener(handles->device_id, &rate_addr,
                                            &AuhalRenderTrampoline::DevicePropertyListener, this);
    handles->nominal_rate_listener_installed = false;
  }
  if (handles->stream_cfg_listener_installed) {
    const AudioObjectPropertyAddress stream_addr{
        .mSelector = kAudioDevicePropertyStreamConfiguration,
        .mScope = kAudioDevicePropertyScopeOutput,
        .mElement = kAudioObjectPropertyElementMain,
    };
    (void)AudioObjectRemovePropertyListener(handles->device_id, &stream_addr,
                                            &AuhalRenderTrampoline::DevicePropertyListener, this);
    handles->stream_cfg_listener_installed = false;
  }
  if (handles->device_alive_listener_installed) {
    const AudioObjectPropertyAddress alive_addr{
        .mSelector = kAudioDevicePropertyDeviceIsAlive,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    (void)AudioObjectRemovePropertyListener(handles->device_id, &alive_addr,
                                            &AuhalRenderTrampoline::DevicePropertyListener, this);
    handles->device_alive_listener_installed = false;
  }
}

bool AuhalDriver::TryStartHardwareLocked(const AuhalDriverConfig& config) {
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
    TeardownHardwareLocked();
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
    TeardownHardwareLocked();
    return false;
  }

  // 4. Bind default output device.
  if (AudioUnitSetProperty(handles->audio_unit, kAudioOutputUnitProperty_CurrentDevice,
                           kAudioUnitScope_Global, 0U, &device_id, sizeof(device_id)) != noErr) {
    TeardownHardwareLocked();
    return false;
  }

  // 5. Request 128-256 frame hardware buffer (2.67-5.33 ms @ 48 kHz), saving prior size for
  //    clean restoration on shutdown, and query latencies.
  const std::uint32_t hw_buf_frames = ConfigureBufferFrameSize(
      device_id, config.requested_buffer_frames, &handles->saved_buffer_frame_size,
      &handles->buffer_frame_size_modified);
  hardware_buffer_frames_.store(hw_buf_frames, std::memory_order_release);
  device_latency_frames_.store(QueryDeviceUInt32Property(device_id, kAudioDevicePropertyLatency,
                                                         kAudioDevicePropertyScopeOutput, 0U),
                               std::memory_order_release);
  device_safety_offset_frames_.store(
      QueryDeviceUInt32Property(device_id, kAudioDevicePropertySafetyOffset,
                                kAudioDevicePropertyScopeOutput, 0U),
      std::memory_order_release);

  // 6. Select 5.1 only when hardware supports >= 6 channels and force_stereo is false.
  const std::uint32_t hw_channels = QueryDeviceOutputChannelCount(device_id);
  const std::uint32_t selected_channels =
      (!config.force_stereo && hw_channels >= xaudio_channels) ? xaudio_channels : 2U;
  output_channels_.store(selected_channels, std::memory_order_release);

  // 7. Configure 48 kHz interleaved float32 stream format on input scope of bus 0.
  const std::uint32_t rate_hz = sample_rate_hz_.load(std::memory_order_acquire);
  AudioStreamBasicDescription asbd{};
  asbd.mSampleRate = static_cast<Float64>(rate_hz);
  asbd.mFormatID = kAudioFormatLinearPCM;
  asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
  asbd.mFramesPerPacket = 1U;
  asbd.mChannelsPerFrame = selected_channels;
  asbd.mBitsPerChannel = 32U;
  asbd.mBytesPerFrame = selected_channels * static_cast<UInt32>(sizeof(float));
  asbd.mBytesPerPacket = asbd.mBytesPerFrame;

  if (AudioUnitSetProperty(handles->audio_unit, kAudioUnitProperty_StreamFormat,
                           kAudioUnitScope_Input, 0U, &asbd, sizeof(asbd)) != noErr) {
    TeardownHardwareLocked();
    return false;
  }

  // Declare explicit ITU-R BS.775 / SMPTE 5.1 channel order (FL, FR, C, LFE, BL, BR) on >= 6-ch
  // sinks so CoreAudio maps surround speakers cleanly without channel scrambling.
  if (selected_channels >= xaudio_channels) {
    AudioChannelLayout layout{};
    layout.mChannelLayoutTag = kAudioChannelLayoutTag_MPEG_5_1_A;
    if (AudioUnitSetProperty(handles->audio_unit, kAudioUnitProperty_AudioChannelLayout,
                             kAudioUnitScope_Input, 0U, &layout, sizeof(layout)) != noErr) {
      XELLO_LOG_WARN(xello::base::LogCategory::kApu,
                     "AuhalDriver: could not set MPEG_5_1_A channel layout on 5.1 AUHAL input bus");
    }
  }

  // 8. Explicitly set MaximumFramesPerSlice so CoreAudio never drops large BT/AirPlay slices.
  UInt32 max_frames_per_slice = std::max<UInt32>(mixer_max_block_frames, hw_buf_frames);
  if (AudioUnitSetProperty(handles->audio_unit, kAudioUnitProperty_MaximumFramesPerSlice,
                           kAudioUnitScope_Global, 0U, &max_frames_per_slice,
                           sizeof(max_frames_per_slice)) != noErr) {
    XELLO_LOG_WARN(xello::base::LogCategory::kApu,
                   "AuhalDriver: could not set MaximumFramesPerSlice={}; RT chunking stays active",
                   static_cast<std::uint32_t>(max_frames_per_slice));
  }

  // 9. Install pure C static render callback.
  AURenderCallbackStruct cb{};
  cb.inputProc = &AuhalRenderTrampoline::Callback;
  cb.inputProcRefCon = this;
  if (AudioUnitSetProperty(handles->audio_unit, kAudioUnitProperty_SetRenderCallback,
                           kAudioUnitScope_Input, 0U, &cb, sizeof(cb)) != noErr) {
    TeardownHardwareLocked();
    return false;
  }

  // 10. Initialize AudioUnit, query hardware os_workgroup_t, and start real-time IO!
  if (AudioUnitInitialize(handles->audio_unit) != noErr) {
    TeardownHardwareLocked();
    return false;
  }
  handles->unit_initialized = true;

  os_workgroup_t wg = QueryAudioWorkgroup(handles->audio_unit, device_id);
  if (wg != nullptr) {
    device_workgroup_ = static_cast<void*>(wg);
  }

  if (AudioOutputUnitStart(handles->audio_unit) != noErr) {
    TeardownHardwareLocked();
    return false;
  }
  handles->unit_started = true;
  InstallDevicePropertyListenersLocked(handles);

  XELLO_LOG_INFO(xello::base::LogCategory::kApu,
                 "AuhalDriver started: {} Hz, {} ch, hw_buf={} frames ({:.2f} ms), workgroup={}",
                 rate_hz, selected_channels, hw_buf_frames, hardware_buffer_latency_ms(),
                 (device_workgroup_ != nullptr) ? "yes" : "no");
  return true;
}

void AuhalDriver::TeardownHardwareLocked() noexcept {
  if (hw_ != nullptr) {
    RemoveDevicePropertyListenersLocked(hw_);
    const AudioDeviceID dev_id = hw_->device_id;
    const UInt32 saved_buf_frames = hw_->saved_buffer_frame_size;
    const bool restore_buf = hw_->buffer_frame_size_modified;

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
    if (restore_buf) {
      RestoreBufferFrameSize(dev_id, saved_buf_frames);
    }
    delete hw_;
    hw_ = nullptr;
  }

  if (device_workgroup_ != nullptr) {
    os_release(device_workgroup_);
    device_workgroup_ = nullptr;
  }
}

void AuhalDriver::ResetConsumerStreamState() noexcept {
  mixer_.Reset();
  stream_primed_ = false;
  idle_fade_pushed_ = false;
  idle_tail_remaining_ = 0U;
  preroll_wait_samples_ = 0U;
}

void AuhalDriver::RenderChunkInternal(float* out_interleaved, std::uint32_t chunk_frames,
                                      std::uint32_t out_channels) noexcept {
  if (out_interleaved == nullptr || chunk_frames == 0U || out_channels == 0U) {
    return;
  }

  const auto emit_silence = [&]() noexcept {
    std::memset(out_interleaved, 0,
                static_cast<std::size_t>(chunk_frames) * out_channels * sizeof(float));
    frames_rendered_.fetch_add(chunk_frames, std::memory_order_relaxed);
  };

  if (ring_buffer_ == nullptr) {
    emit_silence();
    return;
  }

  // Idle DAC path (RT-safe, 0 allocs, 0 locks): before any audio stream has pushed its first
  // frame (cold boot / pre-XAudio2 init), or once an intentional client disconnect finishes
  // draining its smooth fade-out tail, output pure silence and re-arm pre-roll with 0 underruns.
  const bool stream_unstarted = (ring_buffer_->pushed_frames() == 0U);
  const bool idle_when_empty = idle_when_empty_.load(std::memory_order_acquire);
  const std::uint32_t queued = ring_buffer_->QueuedFrames();
  const std::uint32_t max_q = ring_buffer_->max_queued_frames();

  if (stream_unstarted && mixer_.ReservoirAvailableFrames() == 0U) {
    stream_primed_ = false;
    idle_fade_pushed_ = false;
    idle_tail_remaining_ = 0U;
    preroll_wait_samples_ = 0U;
    emit_silence();
    return;
  }

  if (queued > 0U) {
    idle_fade_pushed_ = false;
    idle_tail_remaining_ = 0U;
  }

  if (idle_when_empty && queued == 0U &&
      (mixer_.ReservoirAvailableFrames() == 0U ||
       (idle_fade_pushed_ && idle_tail_remaining_ == 0U))) {
    if (mixer_.ReservoirAvailableFrames() > 0U) {
      mixer_.Reset();
    }
    stream_primed_ = false;
    idle_fade_pushed_ = false;
    idle_tail_remaining_ = 0U;
    preroll_wait_samples_ = 0U;
    emit_silence();
    return;
  }

  // Startup / post-idle stream pre-roll gate (RT-safe, 0 allocs, 0 locks):
  // Hold clean silence (0 underruns) until `ring_buffer_` reaches `effective_preroll` frames so
  // the first CoreAudio callback (256-512 samples) never drains frame #1 into an underrun.
  // Immediately bypass pre-roll when `idle_when_empty` is true (client unregistered after a short
  // burst -> drain cleanly without hanging) or after a bounded grace timeout if a registered
  // client stops submitting a short cue mid-preroll.
  if (!stream_primed_) {
    const std::uint32_t configured_preroll =
        startup_preroll_frames_.load(std::memory_order_acquire);
    const std::uint32_t effective_preroll = (configured_preroll == auto_startup_preroll_frames)
                                                ? ComputeStartupPrerollFrames(max_q)
                                                : std::min(configured_preroll, max_q);

    if (effective_preroll > 1U && !idle_when_empty && queued < effective_preroll) {
      if (queued == 0U) {
        emit_silence();
        return;
      }
      const std::uint32_t max_preroll_wait_samples =
          std::max<std::uint32_t>(effective_preroll * 2U, 4U) * xaudio_frame_samples;
      if (preroll_wait_samples_ < max_preroll_wait_samples) {
        preroll_wait_samples_ += chunk_frames;
        emit_silence();
        return;
      }
    }
    stream_primed_ = true;
    preroll_wait_samples_ = 0U;
  }

  const double ratio = mixer_.UpdateDriftRatio(queued, max_q);
  last_resample_ratio_.store(ratio, std::memory_order_relaxed);

  // Defense-in-depth hard bound: reservoir capacity is 2048 frames (8 x 256-sample frames), so
  // clamping `needed` and bounding refill iterations makes an RT infinite loop impossible.
  const std::uint32_t needed = std::min<std::uint32_t>(
      mixer_.RequiredInputFramesFor(chunk_frames, ratio), mixer_reservoir_capacity);
  constexpr std::uint32_t max_refill_iters = (mixer_reservoir_capacity / xaudio_frame_samples) + 2U;
  for (std::uint32_t iter = 0U;
       iter < max_refill_iters && mixer_.ReservoirAvailableFrames() < needed; ++iter) {
    if (idle_when_empty && ring_buffer_->Empty()) {
      const std::uint32_t pre_fade_res = mixer_.ReservoirAvailableFrames();
      ring_buffer_->FadeOutToSilence(&rt_pop_frame_);
      mixer_.PushReservoirFrame(rt_pop_frame_);
      if (!idle_fade_pushed_) {
        idle_fade_pushed_ = true;
        idle_tail_remaining_ = pre_fade_res + underrun_fade_samples;
      }
    } else {
      (void)ring_buffer_->PopOrFadeOut(&rt_pop_frame_);
      mixer_.PushReservoirFrame(rt_pop_frame_);
    }
  }

  MixerConfig cfg{};
  cfg.force_stereo = force_stereo_.load(std::memory_order_relaxed);
  cfg.mute = muted_.load(std::memory_order_relaxed);
  cfg.master_gain = master_gain_.load(std::memory_order_relaxed);
  cfg.output_channels = out_channels;

  const std::uint32_t res_before_render = mixer_.ReservoirAvailableFrames();
  mixer_.RenderFromReservoir(out_interleaved, chunk_frames, cfg, ratio);
  if (idle_fade_pushed_) {
    const std::uint32_t res_after_render = mixer_.ReservoirAvailableFrames();
    const std::uint32_t consumed_from_res = (res_before_render >= res_after_render)
                                                ? (res_before_render - res_after_render)
                                                : chunk_frames;
    idle_tail_remaining_ = (consumed_from_res >= idle_tail_remaining_)
                               ? 0U
                               : (idle_tail_remaining_ - consumed_from_res);
  }
  frames_rendered_.fetch_add(chunk_frames, std::memory_order_relaxed);
}

void AuhalDriver::RenderInternal(float* out_interleaved, std::uint32_t frame_count,
                                 std::uint32_t out_channels) noexcept {
  if (out_interleaved == nullptr || frame_count == 0U || out_channels == 0U) {
    return;
  }

  std::uint32_t offset = 0U;
  while (offset < frame_count) {
    const std::uint32_t chunk =
        std::min<std::uint32_t>(frame_count - offset, mixer_max_block_frames);
    RenderChunkInternal(out_interleaved + (static_cast<std::size_t>(offset) * out_channels), chunk,
                        out_channels);
    offset += chunk;
  }
  render_callbacks_.fetch_add(1U, std::memory_order_relaxed);
}

void AuhalDriver::RenderForTest(float* out_interleaved, std::uint32_t frame_count) noexcept {
  RenderInternal(out_interleaved, frame_count, output_channels_.load(std::memory_order_relaxed));
}

bool AuhalDriver::InvokeRenderCallbackForTest(float* const* buffer_ptrs, std::uint32_t buffer_count,
                                              std::uint32_t channels_per_buffer,
                                              std::uint32_t frame_count) noexcept {
  if (buffer_ptrs == nullptr || buffer_count == 0U || buffer_count > max_mixer_output_channels) {
    return false;
  }
  alignas(AudioBufferList)
      std::array<std::byte,
                 sizeof(AudioBufferList) + (sizeof(AudioBuffer) * max_mixer_output_channels)>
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

bool AuhalDriver::HasDeviceWorkgroup() const noexcept {
  std::scoped_lock lock(hw_lifecycle_mutex_);
  return device_workgroup_ != nullptr;
}

bool AuhalDriver::JoinDeviceWorkgroup(WorkgroupJoinToken* out_token) const noexcept {
  if (out_token == nullptr) {
    return false;
  }
  out_token->joined = false;
  out_token->workgroup = nullptr;
  std::scoped_lock lock(hw_lifecycle_mutex_);
  if (device_workgroup_ == nullptr) {
    return false;
  }
  // Retain the exact os_workgroup_t joined into the token so LeaveDeviceWorkgroup leaves and
  // releases that exact instance even if a hot-swap replaces or destroys device_workgroup_.
  void* retained_wg = os_retain(device_workgroup_);
  auto* wg = static_cast<os_workgroup_t>(retained_wg);
  auto* token_ptr = reinterpret_cast<os_workgroup_join_token_t>(out_token->storage.data());
  std::memset(token_ptr, 0, sizeof(os_workgroup_join_token_s));
  const int err = os_workgroup_join(wg, token_ptr);
  if (err == 0) {
    out_token->workgroup = retained_wg;
    out_token->joined = true;
    return true;
  }
  os_release(retained_wg);
  return false;
}

void AuhalDriver::LeaveDeviceWorkgroup(WorkgroupJoinToken* token) const noexcept {
  if (token == nullptr || !token->joined) {
    return;
  }
  void* retained_wg = token->workgroup;
  token->workgroup = nullptr;
  token->joined = false;
  if (retained_wg == nullptr) {
    return;
  }
  auto* token_ptr = reinterpret_cast<os_workgroup_join_token_t>(token->storage.data());
  os_workgroup_leave(static_cast<os_workgroup_t>(retained_wg), token_ptr);
  os_release(retained_wg);
}

void AuhalDriver::ConfigureSimulatedHardwareForTest(bool live_hw_mode,
                                                    std::uint64_t initial_frames) noexcept {
  frames_rendered_.store(initial_frames, std::memory_order_release);
  headless_.store(!live_hw_mode, std::memory_order_release);
  device_epoch_.fetch_add(1U, std::memory_order_acq_rel);
}

void AuhalDriver::AdvanceSimulatedFramesRenderedForTest(std::uint64_t delta_frames) noexcept {
  frames_rendered_.fetch_add(delta_frames, std::memory_order_acq_rel);
}

void AuhalDriver::BumpDeviceEpochForTest() noexcept {
  device_epoch_.fetch_add(1U, std::memory_order_acq_rel);
}

double AuhalDriver::hardware_buffer_latency_ms() const noexcept {
  const std::uint32_t sr = sample_rate_hz_.load(std::memory_order_acquire);
  const auto rate = static_cast<double>((sr > 0U) ? sr : xaudio_sample_rate_hz);
  return (static_cast<double>(hardware_buffer_frames_.load(std::memory_order_acquire)) * 1000.0) /
         rate;
}

double AuhalDriver::effective_latency_ms() const noexcept {
  const std::uint32_t sr = sample_rate_hz_.load(std::memory_order_acquire);
  const auto rate = static_cast<double>((sr > 0U) ? sr : xaudio_sample_rate_hz);
  const std::uint32_t queued_frames = (ring_buffer_ != nullptr) ? ring_buffer_->QueuedFrames() : 0U;
  // Cap effective queued frames reported during transient burst check to actual queued samples.
  const double total_samples =
      static_cast<double>(hardware_buffer_frames_.load(std::memory_order_acquire)) +
      (static_cast<double>(queued_frames) * static_cast<double>(xaudio_frame_samples));
  return (total_samples * 1000.0) / rate;
}

}  // namespace xello::apu
