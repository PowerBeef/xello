// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"

#include <algorithm>
#include <chrono>
#include <mach/mach_time.h>
#include <system_error>
#include <utility>
#include <vector>

namespace xello::apu {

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

bool NullAudioSystem::Initialize(xello::memory::Memory* memory) {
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

void NullAudioSystem::SetMuted(bool muted) noexcept {
  muted_.store(muted, std::memory_order_release);
}

bool NullAudioSystem::IsMuted() const noexcept {
  return muted_.load(std::memory_order_acquire);
}

void NullAudioSystem::SetForceStereo(bool force_stereo) noexcept {
  force_stereo_.store(force_stereo, std::memory_order_release);
  speaker_config_.store(force_stereo ? stereo_speaker_config : config_.speaker_config,
                        std::memory_order_release);
}

bool NullAudioSystem::IsForceStereo() const noexcept {
  return force_stereo_.load(std::memory_order_acquire);
}

void NullAudioSystem::StartPumpThread() {
  std::scoped_lock lock(pump_mutex_);
  if (pump_running_) {
    return;
  }
  pump_stop_requested_ = false;
  pump_running_ = true;
  pump_thread_ = xello::base::SpawnThread(xello::base::ThreadRole::kAudioRealtime, "xello-null-apu",
                                          [this]() { PumpThreadMain(); });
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
      XELLO_LOG_ERROR(xello::base::LogCategory::kApu,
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
  mach_timebase_info_data_t tb{};
  (void)::mach_timebase_info(&tb);
  if (tb.numer == 0U || tb.denom == 0U) {
    tb.numer = 1U;
    tb.denom = 1U;
  }

  const auto ns_to_mach = [tb](std::uint64_t ns) noexcept -> std::uint64_t {
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(ns) * tb.denom) / tb.numer);
  };
  const auto mach_to_ns = [tb](std::uint64_t ticks) noexcept -> std::uint64_t {
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(ticks) * tb.numer) / tb.denom);
  };

  const std::uint64_t interval_ns = static_cast<std::uint64_t>(config_.frame_interval_us) * 1000ULL;
  const std::uint64_t interval_mach = std::max<std::uint64_t>(1ULL, ns_to_mach(interval_ns));
  const std::uint64_t fine_window_mach = ns_to_mach(1'500'000ULL);    // 1.5 ms
  const std::uint64_t coarse_margin_mach = ns_to_mach(1'000'000ULL);  // 1.0 ms

  std::uint64_t next_tick_mach = ::mach_absolute_time() + interval_mach;

  for (;;) {
    {
      std::unique_lock lock(pump_mutex_);
      if (pump_stop_requested_) {
        return;
      }
      const std::uint64_t now_mach = ::mach_absolute_time();
      if (next_tick_mach > now_mach + fine_window_mach) {
        const std::uint64_t coarse_ticks = (next_tick_mach - coarse_margin_mach) - now_mach;
        const std::uint64_t coarse_ns = mach_to_ns(coarse_ticks);
        const auto coarse_deadline = std::chrono::steady_clock::now() +
                                     std::chrono::nanoseconds(static_cast<std::int64_t>(coarse_ns));
        if (pump_cv_.wait_until(lock, coarse_deadline, [this]() { return pump_stop_requested_; })) {
          return;
        }
      }
    }

    const std::uint64_t now_after_coarse = ::mach_absolute_time();
    if (next_tick_mach > now_after_coarse) {
      (void)::mach_wait_until(next_tick_mach);
    }

    {
      std::scoped_lock lock(pump_mutex_);
      if (pump_stop_requested_) {
        return;
      }
    }

    PumpOnce();

    const std::uint64_t after_tick = ::mach_absolute_time();
    next_tick_mach += interval_mach;
    if (after_tick > next_tick_mach + (interval_mach * 2ULL)) {
      next_tick_mach = after_tick + interval_mach;
    }
  }
}

}  // namespace xello::apu
