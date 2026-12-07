// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/xaudio_bridge.h"

#include "xello/apu/auhal_driver.h"
#include "xello/apu/vdsp_mixer.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/memory/memory.h"

#include <array>
#include <chrono>
#include <system_error>
#include <utility>

namespace xello::apu {

namespace {

constexpr std::uint32_t min_pump_interval_us = 100U;

[[nodiscard]] bool IsGuestFrameReadable(const xello::memory::Memory& memory,
                                        std::uint32_t guest_addr) noexcept {
  if (!memory.IsInitialized() || memory.virtual_membase() == nullptr || guest_addr == 0U) {
    return false;
  }
  const std::uint64_t end_addr = static_cast<std::uint64_t>(guest_addr) + xaudio_frame_bytes;
  if (end_addr > xello::memory::virtual_address_space_size) {
    return false;
  }
  const auto& spt = memory.shadow_page_table();
  const std::uint32_t first_page = guest_addr >> xello::memory::guest_page_shift_4k;
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> xello::memory::guest_page_shift_4k);
  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    const auto entry = spt.Load(page);
    if (!entry.IsAllocated() || !entry.IsReadable()) {
      return false;
    }
  }
  return true;
}

}  // namespace

XAudioBridge::~XAudioBridge() {
  Shutdown();
}

bool XAudioBridge::Initialize(xello::memory::Memory* memory, SpscAudioRingBuffer* ring_buffer,
                              AuhalDriver* driver, const XAudioBridgeConfig& config) {
  if (initialized_.load(std::memory_order_acquire)) {
    Shutdown();
  }

  config_ = config;
  if (config_.frame_interval_us < min_pump_interval_us) {
    config_.frame_interval_us = min_pump_interval_us;
  }

  {
    std::scoped_lock lock(clients_mutex_, producer_mutex_);
    memory_ = memory;
    ring_buffer_ = ring_buffer;
    driver_ = driver;
    if (driver_ != nullptr) {
      driver_->SetIdleWhenEmpty(true);
      driver_->SetStartupPrerollFrames(config_.startup_preroll_frames);
    }
    for (auto& slot : clients_) {
      slot = ClientSlot{};
    }
    client_staging_frame_.Clear();
    mix_accum_frame_.Clear();
    mix_submitted_mask_ = 0U;
    mix_has_samples_ = false;
    pump_quantum_depth_ = 0U;
  }

  frames_submitted_.store(0U, std::memory_order_relaxed);
  callbacks_invoked_.store(0U, std::memory_order_relaxed);
  workgroup_joined_.store(false, std::memory_order_release);
  pump_stop_atomic_.store(false, std::memory_order_release);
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
    // Strict lock order: clients_mutex_ -> producer_mutex_ so any in-flight SubmitFrame /
    // SubmitHostFrame completes before memory_ / ring_buffer_ are cleared and destroyed.
    std::scoped_lock lock(clients_mutex_, producer_mutex_);
    memory_ = nullptr;
    ring_buffer_ = nullptr;
    if (driver_ != nullptr) {
      driver_->SetIdleWhenEmpty(true);
      driver_->SetStartupPrerollFrames(config_.startup_preroll_frames);
    }
    driver_ = nullptr;
    for (std::size_t i = 0U; i < clients_.size(); ++i) {
      detached_callbacks[i] = std::move(clients_[i].callback);
      clients_[i] = ClientSlot{};
    }
    client_staging_frame_.Clear();
    mix_accum_frame_.Clear();
    mix_submitted_mask_ = 0U;
    mix_has_samples_ = false;
    pump_quantum_depth_ = 0U;
  }
}

std::uint32_t XAudioBridge::ActiveClientMaskLocked() const noexcept {
  std::uint32_t mask = 0U;
  for (std::uint32_t i = 0U; i < max_audio_clients; ++i) {
    if (clients_[i].active) {
      mask |= (1U << i);
    }
  }
  return mask;
}

void XAudioBridge::FlushMixQuantumLocked(bool mark_stream_active) noexcept {
  if (!mix_has_samples_) {
    mix_submitted_mask_ = 0U;
    return;
  }
  if (ring_buffer_ != nullptr) {
    if (AudioFrame* slot = ring_buffer_->BeginWrite(); slot != nullptr) {
      *slot = mix_accum_frame_;
      ring_buffer_->CommitWrite();
      if (mark_stream_active && driver_ != nullptr) {
        driver_->SetIdleWhenEmpty(false);
      }
    }
  }
  mix_accum_frame_.Clear();
  mix_submitted_mask_ = 0U;
  mix_has_samples_ = false;
  frames_submitted_.fetch_add(1U, std::memory_order_acq_rel);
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
    std::scoped_lock lock(clients_mutex_, producer_mutex_);
    if (!clients_[client_index].active) {
      return false;
    }
    detached = std::move(clients_[client_index].callback);
    clients_[client_index] = ClientSlot{};
    // Clear the departing slot's bit from mix_submitted_mask_ while keeping mix_has_samples_ intact
    // so rapid cutscene unregister -> re-register of the same slot mid-quantum never causes a
    // spurious duplicate-submit double-flush or loses already-accumulated audio.
    mix_submitted_mask_ &= ~(1U << client_index);

    const std::uint32_t active_mask = ActiveClientMaskLocked();
    if (pump_quantum_depth_ == 0U && mix_has_samples_ &&
        (active_mask == 0U || (mix_submitted_mask_ & active_mask) == active_mask)) {
      FlushMixQuantumLocked(/*mark_stream_active=*/active_mask != 0U);
    }
    if (active_mask == 0U && driver_ != nullptr) {
      driver_->SetIdleWhenEmpty(true);
    }
  }
  return true;
}

bool XAudioBridge::SubmitFrame(std::uint32_t client_index, std::uint32_t samples_guest_ptr) {
  if (client_index >= max_audio_clients) {
    return false;
  }

  // Strict lock order: clients_mutex_ -> producer_mutex_. memory_ and ring_buffer_ are read and
  // dereferenced strictly while producer_mutex_ is held so Shutdown() can never race them.
  std::scoped_lock lock(clients_mutex_, producer_mutex_);
  if (!clients_[client_index].active) {
    return false;
  }

  clients_[client_index].last_samples_ptr = samples_guest_ptr;
  ++clients_[client_index].frames_submitted;

  if (memory_ != nullptr && samples_guest_ptr != 0U &&
      IsGuestFrameReadable(*memory_, samples_guest_ptr)) {
    memory_->CopyFromGuest(guest_staging_bytes_.data(), samples_guest_ptr,
                           guest_staging_bytes_.size());
    VdspMixer::ConvertGuestBigEndianFloatPlanar(guest_staging_bytes_, &client_staging_frame_);
  } else {
    client_staging_frame_.Clear();
  }

  const std::uint32_t client_bit = 1U << client_index;
  if ((mix_submitted_mask_ & client_bit) != 0U) {
    // Same client submitted a second frame before this quantum flushed -> emit previous mix first.
    FlushMixQuantumLocked();
  }

  if (!mix_has_samples_) {
    mix_accum_frame_ = client_staging_frame_;
  } else {
    VdspMixer::AccumulateFrame(client_staging_frame_, &mix_accum_frame_);
  }
  mix_submitted_mask_ |= client_bit;
  mix_has_samples_ = true;

  const std::uint32_t active_mask = ActiveClientMaskLocked();
  if (pump_quantum_depth_ == 0U && (mix_submitted_mask_ & active_mask) == active_mask) {
    FlushMixQuantumLocked();
  }

  return true;
}

bool XAudioBridge::SubmitHostFrame(const AudioFrame& frame) noexcept {
  std::scoped_lock prod_lock(producer_mutex_);
  if (ring_buffer_ == nullptr) {
    return false;
  }
  const bool pushed = ring_buffer_->TryPush(frame);
  if (pushed) {
    if (driver_ != nullptr) {
      driver_->SetIdleWhenEmpty(false);
    }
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
  pump_stop_atomic_.store(false, std::memory_order_release);
  pump_running_ = true;
  pump_thread_ = xello::base::SpawnThread(xello::base::ThreadRole::kAudioRealtime, "xello-xaudio",
                                          [this]() { PumpThreadMain(); });
}

void XAudioBridge::StopPumpThread() noexcept {
  pump_stop_atomic_.store(true, std::memory_order_release);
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
                      "XAudioBridge: failed to join pump thread: {}", err.what());
    }
  }
}

void XAudioBridge::PumpOnce() {
  struct PendingCallback {
    AudioClientCallback callback;
    std::uint32_t context_ptr = 0U;
  };
  // Fixed stack array (max 8 clients): zero dynamic vector allocations on pump cadence.
  std::array<PendingCallback, max_audio_clients> to_invoke{};
  std::size_t invoke_count = 0U;

  {
    std::scoped_lock lock(clients_mutex_, producer_mutex_);
    if (pump_quantum_depth_ == 0U && mix_has_samples_) {
      // Flush any partial async submissions from the previous quantum before starting a new one.
      FlushMixQuantumLocked();
    }
    for (const auto& slot : clients_) {
      if (slot.active && slot.callback && invoke_count < to_invoke.size()) {
        to_invoke[invoke_count++] = PendingCallback{
            .callback = slot.callback,
            .context_ptr = slot.context_ptr,
        };
      }
    }
    ++pump_quantum_depth_;
  }

  struct QuantumScopeGuard {
    XAudioBridge* self = nullptr;
    explicit QuantumScopeGuard(XAudioBridge* bridge) noexcept : self(bridge) {}
    ~QuantumScopeGuard() noexcept {
      std::scoped_lock prod_lock(self->producer_mutex_);
      if (self->pump_quantum_depth_ > 0U) {
        --self->pump_quantum_depth_;
      }
      if (self->pump_quantum_depth_ == 0U && self->mix_has_samples_) {
        self->FlushMixQuantumLocked();
      }
    }
    QuantumScopeGuard(const QuantumScopeGuard&) = delete;
    QuantumScopeGuard& operator=(const QuantumScopeGuard&) = delete;
  };
  QuantumScopeGuard quantum_guard{this};

  for (std::size_t i = 0U; i < invoke_count; ++i) {
    callbacks_invoked_.fetch_add(1U, std::memory_order_acq_rel);
    to_invoke[i].callback(to_invoke[i].context_ptr);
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
  // Intentionally stay on QOS_CLASS_USER_INTERACTIVE outside the CoreAudio hardware RT
  // os_workgroup_t: PumpThreadMain acquires mutexes, waits on condition variables, and dispatches
  // guest callbacks, which would violate CoreAudio RT workgroup invariants and cause priority
  // inversion if joined to the hardware IOProc workgroup.
  workgroup_joined_.store(false, std::memory_order_release);

  // Dynamically track hardware vs headless mode inside the loop so CoreAudio output hotplug
  // transitions or temporary DAC stalls never freeze guest audio pumping.
  constexpr auto hw_poll_slice = std::chrono::milliseconds(1);
  constexpr auto hw_stall_timeout = std::chrono::milliseconds(25);
  constexpr auto topup_cooldown = std::chrono::milliseconds(2);
  constexpr std::uint64_t max_catchup_samples =
      static_cast<std::uint64_t>(xaudio_frame_samples) * 4U;
  const auto interval = std::chrono::microseconds(config_.frame_interval_us);

  std::uint64_t next_hw_sample = 0U;
  std::uint64_t last_hw_rendered = 0U;
  std::uint64_t last_device_epoch = 0U;
  std::uint64_t last_topup_submitted = frames_submitted_.load(std::memory_order_acquire);
  auto last_hw_progress = std::chrono::steady_clock::now();
  auto last_topup_time = last_hw_progress;
  bool hw_stalled = false;
  bool had_clients = false;
  bool cushion_reached = false;
  bool was_live_hw = false;
  auto next_tick = std::chrono::steady_clock::now() + interval;

  for (;;) {
    {
      std::unique_lock lock(pump_mutex_);
      if (pump_stop_requested_) {
        break;
      }
    }

    const bool live_hardware_pacing =
        driver_ != nullptr && !driver_->IsHeadless() && driver_->IsRunning();

    if (live_hardware_pacing) {
      const std::uint64_t hw_rendered = driver_->frames_rendered();
      const std::uint64_t cur_epoch = driver_->device_epoch();
      const auto now = std::chrono::steady_clock::now();

      // Rebase `next_hw_sample` cleanly on initial live-HW entry, device hot-swap epoch change,
      // or counter reset across output reconfiguration.
      if (!was_live_hw || cur_epoch != last_device_epoch || hw_rendered < last_hw_rendered) {
        if (!was_live_hw) {
          had_clients = false;
        }
        next_hw_sample = hw_rendered;
        last_hw_rendered = hw_rendered;
        last_device_epoch = cur_epoch;
        last_hw_progress = now;
        last_topup_submitted = frames_submitted_.load(std::memory_order_acquire);
        last_topup_time = now;
        cushion_reached = false;
        hw_stalled = false;
        was_live_hw = true;
      } else if (hw_rendered > last_hw_rendered) {
        if (hw_stalled) {
          // Resuming from steady_clock fallback: rebase crystal-locked phase onto live hardware.
          next_hw_sample = hw_rendered;
          last_topup_submitted = frames_submitted_.load(std::memory_order_acquire);
          last_topup_time = now;
          cushion_reached = false;
          hw_stalled = false;
        }
        last_hw_rendered = hw_rendered;
        last_hw_progress = now;
      } else if (!hw_stalled && (now - last_hw_progress) >= hw_stall_timeout) {
        // CoreAudio DAC counter stalled for >= 25 ms (hot-swap, device sleep, or muted sandbox):
        // fall back seamlessly to steady_clock pacing until frames_rendered() resumes advancing.
        hw_stalled = true;
        next_tick = now + interval;
      }

      if (hw_stalled) {
        {
          std::unique_lock lock(pump_mutex_);
          if (pump_cv_.wait_until(lock, next_tick, [this]() { return pump_stop_requested_; })) {
            break;
          }
        }
        PumpOnce();
        const auto after = std::chrono::steady_clock::now();
        next_tick += interval;
        if (next_tick < after) {
          next_tick = after + interval;
        }
        continue;
      }

      // Crystal-lock the 256-sample (5.333 ms) XAudio2 pump cadence directly to CoreAudio's exact
      // 48 kHz hardware sample counter (`driver_->frames_rendered()`), eliminating macOS timer
      // coalescing drops and guest<->host clock drift while smoothly maintaining the scaled
      // steady-state ring cushion (`ComputeTargetQueuedFrames(max_q)`).
      if (hw_rendered == 0U) {
        std::unique_lock lock(pump_mutex_);
        if (pump_cv_.wait_for(lock, hw_poll_slice, [this]() { return pump_stop_requested_; })) {
          break;
        }
        continue;
      }

      const bool has_clients = active_client_count() > 0U;
      const std::uint64_t submitted_now = frames_submitted_.load(std::memory_order_acquire);
      const std::uint32_t target_cushion =
          (ring_buffer_ != nullptr) ? ComputeTargetQueuedFrames(ring_buffer_->max_queued_frames())
                                    : default_target_queued_frames;

      if (!has_clients) {
        had_clients = false;
        cushion_reached = false;
        next_hw_sample = hw_rendered;
        last_topup_submitted = submitted_now;
        last_topup_time = now;
      } else if (!had_clients) {
        PumpOnce();
        had_clients = true;
        cushion_reached = false;
        // Schedule the second quantum immediately on the next 1 ms poll slice while the RT
        // pre-roll gate holds clean silence, then allow feedback-paced top-ups to fill cleanly up
        // to target_cushion without burst overdrive or DPC queue flooding.
        next_hw_sample = hw_rendered;
        last_topup_submitted = submitted_now;
        last_topup_time = now;
      } else {
        if (hw_rendered > next_hw_sample + max_catchup_samples) {
          next_hw_sample = hw_rendered;
        }
        bool pumped_this_slice = false;
        while (hw_rendered >= next_hw_sample &&
               !pump_stop_atomic_.load(std::memory_order_acquire)) {
          PumpOnce();
          next_hw_sample += xaudio_frame_samples;
          pumped_this_slice = true;
        }

        // Smooth feedback-paced cushion replenishment with 1-frame hysteresis:
        //  - Normal steady-state 1-frame pop/push oscillation ([target - 1, target]) keeps pure
        //    1:1 crystal-locked 48 kHz cadence with zero extra pumps and zero pitch warble.
        //  - On initial startup fill or genuine cushion erosion (queued <= target - 2 after a
        //    zone-load DPC stall), issue at most one extra pump per `topup_cooldown` ONLY after
        //    `frames_submitted_` advances, preventing DPC queue flooding during a stall and
        //    preventing spurious bursts when a callback does not submit frames.
        const std::uint64_t submitted_after_hw = frames_submitted_.load(std::memory_order_acquire);
        const std::uint32_t queued_after_hw =
            (ring_buffer_ != nullptr) ? ring_buffer_->QueuedFrames() : 0U;
        if (queued_after_hw >= target_cushion) {
          cushion_reached = true;
          last_topup_submitted = submitted_after_hw;
        } else if (queued_after_hw + 1U < target_cushion) {
          cushion_reached = false;
        }

        if (!pumped_this_slice && !cushion_reached &&
            !pump_stop_atomic_.load(std::memory_order_acquire) &&
            queued_after_hw < target_cushion && submitted_after_hw > last_topup_submitted &&
            (now - last_topup_time) >= topup_cooldown) {
          last_topup_submitted = submitted_after_hw;
          last_topup_time = now;
          PumpOnce();
        }
      }

      {
        std::unique_lock lock(pump_mutex_);
        if (pump_cv_.wait_for(lock, hw_poll_slice, [this]() { return pump_stop_requested_; })) {
          break;
        }
      }
    } else {
      if (was_live_hw) {
        next_tick = std::chrono::steady_clock::now() + interval;
        was_live_hw = false;
        hw_stalled = false;
      }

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
}

}  // namespace xello::apu
