// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/threading.h"

#include <chrono>
#include <system_error>
#include <utility>
#include <vector>

namespace xmetal::apu {

namespace {

constexpr std::uint32_t min_audio_interval_us = 100U;

}  // namespace

NullAudioSystem::NullAudioSystem(NullAudioConfig config) noexcept
    : config_(config), speaker_config_(config.speaker_config) {
  if (config_.frame_interval_us < min_audio_interval_us) {
    config_.frame_interval_us = min_audio_interval_us;
  }
}

NullAudioSystem::~NullAudioSystem() {
  Shutdown();
}

bool NullAudioSystem::Initialize(xmetal::memory::Memory* memory) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  {
    std::scoped_lock lock(clients_mutex_);
    memory_ = memory;
    for (auto& slot : clients_) {
      slot = ClientSlot{};
    }
  }
  frames_submitted_.store(0U, std::memory_order_relaxed);
  callbacks_invoked_.store(0U, std::memory_order_relaxed);
  initialized_.store(true, std::memory_order_release);

  if (config_.enable_pump_thread) {
    StartPumpThread();
  }
  return true;
}

void NullAudioSystem::Shutdown() {
  StopPumpThread();
  initialized_.store(false, std::memory_order_release);

  std::array<AudioClientCallback, max_audio_clients> detached_callbacks;
  {
    std::scoped_lock lock(clients_mutex_);
    memory_ = nullptr;
    for (std::size_t i = 0U; i < clients_.size(); ++i) {
      detached_callbacks[i] = std::move(clients_[i].callback);
      clients_[i] = ClientSlot{};
    }
  }
  // Destroy detached callbacks outside clients_mutex_.
}

bool NullAudioSystem::RegisterClient(AudioClientCallback cb, std::uint32_t context_ptr,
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
      return true;
    }
  }
  return false;
}

bool NullAudioSystem::UnregisterClient(std::uint32_t client_index) {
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

bool NullAudioSystem::SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) {
  if (client_index >= max_audio_clients) {
    return false;
  }

  {
    std::scoped_lock lock(clients_mutex_);
    if (!clients_[client_index].active) {
      return false;
    }
    clients_[client_index].last_samples_ptr = samples_guest_ptr;
    ++clients_[client_index].frames_submitted;
  }

  frames_submitted_.fetch_add(1U, std::memory_order_acq_rel);
  return true;
}

std::uint32_t NullAudioSystem::GetSpeakerConfig() const noexcept {
  return speaker_config_.load(std::memory_order_acquire);
}

std::uint64_t NullAudioSystem::frames_submitted() const noexcept {
  return frames_submitted_.load(std::memory_order_acquire);
}

std::string_view NullAudioSystem::BackendName() const noexcept {
  return "null";
}

void NullAudioSystem::StartPumpThread() {
  std::scoped_lock lock(pump_mutex_);
  if (pump_running_) {
    return;
  }
  pump_stop_requested_ = false;
  pump_running_ = true;
  pump_thread_ = xmetal::base::SpawnThread(xmetal::base::ThreadRole::kBackgroundIo,
                                           "xmetal-null-apu", [this]() { PumpThreadMain(); });
}

void NullAudioSystem::StopPumpThread() noexcept {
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
                       "NullAudioSystem: failed to join pump thread: {}", err.what());
    }
  }
}

void NullAudioSystem::PumpOnce() {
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

void NullAudioSystem::SetSpeakerConfig(std::uint32_t speaker_config) noexcept {
  speaker_config_.store(speaker_config, std::memory_order_release);
}

bool NullAudioSystem::IsPumpThreadRunning() const noexcept {
  std::scoped_lock lock(pump_mutex_);
  return pump_running_;
}

std::uint32_t NullAudioSystem::active_client_count() const noexcept {
  std::scoped_lock lock(clients_mutex_);
  std::uint32_t count = 0U;
  for (const auto& slot : clients_) {
    if (slot.active) {
      ++count;
    }
  }
  return count;
}

std::uint32_t NullAudioSystem::last_submitted_samples_ptr(
    std::uint32_t client_index) const noexcept {
  if (client_index >= max_audio_clients) {
    return 0U;
  }
  std::scoped_lock lock(clients_mutex_);
  return clients_[client_index].active ? clients_[client_index].last_samples_ptr : 0U;
}

void NullAudioSystem::PumpThreadMain() {
  const auto interval = std::chrono::microseconds(config_.frame_interval_us);
  auto next_tick = std::chrono::steady_clock::now() + interval;

  for (;;) {
    {
      std::unique_lock lock(pump_mutex_);
      if (pump_cv_.wait_until(lock, next_tick, [this]() { return pump_stop_requested_; })) {
        return;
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

}  // namespace xmetal::apu
