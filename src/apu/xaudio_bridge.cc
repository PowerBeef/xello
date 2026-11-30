// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/xaudio_bridge.h"

#include "xmetal/apu/auhal_driver.h"
#include "xmetal/apu/vdsp_mixer.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/threading.h"
#include "xmetal/memory/memory.h"

#include <chrono>
#include <system_error>
#include <utility>
#include <vector>

namespace xmetal::apu {

namespace {

constexpr std::uint32_t min_pump_interval_us = 100U;

}  // namespace

XAudioBridge::~XAudioBridge() {
  Shutdown();
}

bool XAudioBridge::Initialize(xmetal::memory::Memory* memory, SpscAudioRingBuffer* ring_buffer,
                              AuhalDriver* driver, const XAudioBridgeConfig& config) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  config_ = config;
  if (config_.frame_interval_us < min_pump_interval_us) {
    config_.frame_interval_us = min_pump_interval_us;
  }

  {
    std::scoped_lock lock(clients_mutex_);
    memory_ = memory;
    ring_buffer_ = ring_buffer;
    driver_ = driver;
    for (auto& slot : clients_) {
      slot = ClientSlot{};
    }
  }

  frames_submitted_.store(0U, std::memory_order_relaxed);
  callbacks_invoked_.store(0U, std::memory_order_relaxed);
  workgroup_joined_.store(false, std::memory_order_release);
  initialized_.store(true, std::memory_order_release);

  if (config_.enable_pump_thread) {
    StartPumpThread();
  }
  return true;
}

void XAudioBridge::Shutdown() noexcept {
  StopPumpThread();
  initialized_.store(false, std::memory_order_release);
  workgroup_joined_.store(false, std::memory_order_release);

  std::array<AudioClientCallback, max_audio_clients> detached_callbacks;
  {
    std::scoped_lock lock(clients_mutex_);
    memory_ = nullptr;
    ring_buffer_ = nullptr;
    driver_ = nullptr;
    for (std::size_t i = 0U; i < clients_.size(); ++i) {
      detached_callbacks[i] = std::move(clients_[i].callback);
      clients_[i] = ClientSlot{};
    }
  }
}

bool XAudioBridge::RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
                                  std::uint32_t* out_client_index) {
  if (out_client_index == nullptr) {
    return false;
  }

  std::scoped_lock lock(clients_mutex_);
  for (std::uint32_t i = 0U; i < max_audio_clients; ++i) {
    if (!clients_[i].active) {
      clients_[i].active = true;
      clients_[i].callback = std::move(cb);
      clients_[i].context_ptr = context_ptr;
      clients_[i].last_samples_ptr = 0U;
      clients_[i].frames_submitted = 0U;
      *out_client_index = i;
      pump_cv_.notify_one();
      return true;
    }
  }
  return false;
}

bool XAudioBridge::UnregisterClient(std::uint32_t client_index) {
  if (client_index >= max_audio_clients) {
    return false;
  }

  AudioClientCallback detached;
  {
    std::scoped_lock lock(clients_mutex_);
    if (!clients_[client_index].active) {
      return false;
    }
    detached = std::move(clients_[client_index].callback);
    clients_[client_index] = ClientSlot{};
  }
  return true;
}

bool XAudioBridge::SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) {
  if (client_index >= max_audio_clients) {
    return false;
  }

  xmetal::memory::Memory* mem = nullptr;
  SpscAudioRingBuffer* ring = nullptr;
  {
    std::scoped_lock lock(clients_mutex_);
    if (!clients_[client_index].active) {
      return false;
    }
    clients_[client_index].last_samples_ptr = samples_guest_ptr;
    ++clients_[client_index].frames_submitted;
    mem = memory_;
    ring = ring_buffer_;
  }

  if (ring != nullptr) {
    std::scoped_lock prod_lock(producer_mutex_);
    if (AudioFrame* slot = ring->BeginWrite(); slot != nullptr) {
      if (mem != nullptr && mem->IsInitialized() && samples_guest_ptr != 0U) {
        mem->CopyFromGuest(guest_staging_bytes_.data(), samples_guest_ptr,
                           guest_staging_bytes_.size());
        VdspMixer::ConvertGuestBigEndianFloatPlanar(guest_staging_bytes_, slot);
      } else {
        slot->Clear();
      }
      ring->CommitWrite();
    }
  }

  frames_submitted_.fetch_add(1U, std::memory_order_acq_rel);
  return true;
}

bool XAudioBridge::SubmitHostFrame(const AudioFrame& frame) noexcept {
  if (ring_buffer_ == nullptr) {
    return false;
  }
  std::scoped_lock prod_lock(producer_mutex_);
  const bool pushed = ring_buffer_->TryPush(frame);
  if (pushed) {
    frames_submitted_.fetch_add(1U, std::memory_order_acq_rel);
  }
  return pushed;
}

void XAudioBridge::StartPumpThread() {
  std::scoped_lock lock(pump_mutex_);
  if (pump_running_) {
    return;
  }
  pump_stop_requested_ = false;
  pump_running_ = true;
  pump_thread_ = xmetal::base::SpawnThread(xmetal::base::ThreadRole::kAudioRealtime,
                                           "xmetal-xaudio", [this]() { PumpThreadMain(); });
}

void XAudioBridge::StopPumpThread() noexcept {
  std::thread thread_to_join;
  {
    std::scoped_lock lock(pump_mutex_);
    if (!pump_running_ && !pump_thread_.joinable()) {
      return;
    }
    pump_stop_requested_ = true;
    thread_to_join = std::move(pump_thread_);
    pump_running_ = false;
  }
  pump_cv_.notify_all();

  if (thread_to_join.joinable()) {
    try {
      thread_to_join.join();
    } catch (const std::system_error& err) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kApu,
                       "XAudioBridge: failed to join pump thread: {}", err.what());
    }
  }
}

void XAudioBridge::PumpOnce() {
  struct PendingCallback {
    AudioClientCallback callback;
    std::uint32_t context_ptr = 0U;
  };
  std::vector<PendingCallback> to_invoke;
  to_invoke.reserve(max_audio_clients);

  {
    std::scoped_lock lock(clients_mutex_);
    for (const auto& slot : clients_) {
      if (slot.active && slot.callback) {
        to_invoke.push_back(PendingCallback{
            .callback = slot.callback,
            .context_ptr = slot.context_ptr,
        });
      }
    }
  }

  for (const auto& item : to_invoke) {
    callbacks_invoked_.fetch_add(1U, std::memory_order_acq_rel);
    item.callback(item.context_ptr);
  }
}

bool XAudioBridge::IsPumpThreadRunning() const noexcept {
  std::scoped_lock lock(pump_mutex_);
  return pump_running_;
}

std::uint32_t XAudioBridge::active_client_count() const noexcept {
  std::scoped_lock lock(clients_mutex_);
  std::uint32_t count = 0U;
  for (const auto& slot : clients_) {
    if (slot.active) {
      ++count;
    }
  }
  return count;
}

std::uint32_t XAudioBridge::last_submitted_samples_ptr(std::uint32_t client_index) const noexcept {
  if (client_index >= max_audio_clients) {
    return 0U;
  }
  std::scoped_lock lock(clients_mutex_);
  return clients_[client_index].active ? clients_[client_index].last_samples_ptr : 0U;
}

void XAudioBridge::PumpThreadMain() {
  WorkgroupJoinToken wg_token{};
  if (driver_ != nullptr && driver_->JoinDeviceWorkgroup(&wg_token)) {
    workgroup_joined_.store(true, std::memory_order_release);
  }

  const bool live_hardware_pacing =
      driver_ != nullptr && !driver_->IsHeadless() && driver_->IsRunning();

  if (live_hardware_pacing) {
    // Crystal-lock the 256-sample (5.333 ms) XAudio2 pump cadence directly to CoreAudio's exact
    // 48 kHz hardware sample counter (`driver_->frames_rendered()`), eliminating macOS timer
    // coalescing drops and guest<->host clock drift while keeping steady-state latency <= 8.00 ms.
    constexpr auto hw_poll_slice = std::chrono::milliseconds(1);
    constexpr std::uint64_t max_catchup_samples =
        static_cast<std::uint64_t>(xaudio_frame_samples) * 4U;

    std::uint64_t next_hw_sample = 0U;
    bool had_clients = false;

    for (;;) {
      {
        std::unique_lock lock(pump_mutex_);
        if (pump_stop_requested_) {
          break;
        }
      }

      const std::uint64_t hw_rendered = driver_->frames_rendered();
      if (hw_rendered == 0U) {
        std::unique_lock lock(pump_mutex_);
        if (pump_cv_.wait_for(lock, hw_poll_slice, [this]() { return pump_stop_requested_; })) {
          break;
        }
        continue;
      }

      const bool has_clients = active_client_count() > 0U;
      if (!has_clients) {
        had_clients = false;
        next_hw_sample = hw_rendered;
      } else if (!had_clients) {
        PumpOnce();
        had_clients = true;
        next_hw_sample = hw_rendered + xaudio_frame_samples;
      } else {
        if (hw_rendered > next_hw_sample + max_catchup_samples) {
          next_hw_sample = hw_rendered;
        }
        while (hw_rendered >= next_hw_sample) {
          PumpOnce();
          next_hw_sample += xaudio_frame_samples;
        }
      }

      {
        std::unique_lock lock(pump_mutex_);
        if (pump_cv_.wait_for(lock, hw_poll_slice, [this]() { return pump_stop_requested_; })) {
          break;
        }
      }
    }
  } else {
    const auto interval = std::chrono::microseconds(config_.frame_interval_us);
    auto next_tick = std::chrono::steady_clock::now() + interval;

    for (;;) {
      {
        std::unique_lock lock(pump_mutex_);
        if (pump_cv_.wait_until(lock, next_tick, [this]() { return pump_stop_requested_; })) {
          break;
        }
      }

      PumpOnce();

      const auto now = std::chrono::steady_clock::now();
      next_tick += interval;
      if (next_tick < now) {
        next_tick = now + interval;
      }
    }
  }

  workgroup_joined_.store(false, std::memory_order_release);
  if (driver_ != nullptr && wg_token.joined) {
    driver_->LeaveDeviceWorkgroup(&wg_token);
  }
}

}  // namespace xmetal::apu
