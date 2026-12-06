// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/xobject.h"

#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace xello::kernel {

namespace {

std::atomic<std::uint32_t> g_next_host_waiter_id{0xF0000001U};

[[nodiscard]] std::chrono::steady_clock::time_point ComputeSafeDeadline(
    std::uint64_t timeout_ns) noexcept {
  const auto now = std::chrono::steady_clock::now();
  // Cap relative wait duration at 1 year so steady_clock + delta and Darwin pthread_cond_timedwait
  // never overflow signed 64-bit nanoseconds or Y2038 timespec bounds.
  constexpr std::uint64_t max_safe_ns = 365ULL * 24ULL * 3600ULL * 1'000'000'000ULL;
  const auto max_delta = std::chrono::steady_clock::time_point::max() - now;
  const auto max_delta_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(max_delta).count());
  const std::uint64_t clamped_ns = std::min({timeout_ns, max_safe_ns, max_delta_ns});
  return now + std::chrono::nanoseconds(static_cast<std::int64_t>(clamped_ns));
}

}  // namespace

struct XObject::WaitRegistration {
  static constexpr std::size_t k_inline_capacity = 4U;

  std::span<XObject* const> objects;
  WaitCoordinator* coord = nullptr;
  XThread* owner_thread = nullptr;
  WaiterNode node{};
  std::array<std::uint64_t, k_inline_capacity> inline_pulse_epochs{};
  std::vector<std::uint64_t> overflow_pulse_epochs;
  std::array<WaitObjectLink, k_inline_capacity> inline_links{};
  std::vector<WaitObjectLink> overflow_links;
  std::uint64_t acquired_mask = 0ULL;
  bool active = false;

  explicit WaitRegistration(std::span<XObject* const> objs) : objects(objs) {
    if (objects.size() > k_inline_capacity) {
      overflow_pulse_epochs.resize(objects.size(), 0U);
      overflow_links.resize(objects.size());
    }
  }

  [[nodiscard]] std::uint64_t& PulseEpochAt(std::size_t index) noexcept {
    return (objects.size() > k_inline_capacity) ? overflow_pulse_epochs[index]
                                                : inline_pulse_epochs[index];
  }

  [[nodiscard]] WaitObjectLink& LinkAt(std::size_t index) noexcept {
    return (objects.size() > k_inline_capacity) ? overflow_links[index] : inline_links[index];
  }

  void BeginLocked(WaitCoordinator& c, XThread* thr, bool is_wait_all) {
    if (active) {
      return;
    }
    coord = &c;
    owner_thread = thr;
    node.is_wait_all = is_wait_all;
    node.woken.store(false, std::memory_order_relaxed);
    node.park = coord->AcquireParkStateLocked();
    coord->RegisterWaiterLocked(&node);
    if (owner_thread != nullptr) {
      owner_thread->AttachActiveWaiterLocked(&node);
    }
    for (std::size_t i = 0U; i < objects.size(); ++i) {
      if (objects[i] != nullptr) {
        PulseEpochAt(i) = objects[i]->PulseEpochLocked();
        objects[i]->OnWaitBeginLocked();
        WaitObjectLink& link = LinkAt(i);
        link.object = objects[i];
        link.waiter = &node;
        objects[i]->LinkWaiterLocked(&link);
      }
    }
    active = true;
  }

  void RefreshPulseEpochsLocked() noexcept {
    if (!active) {
      return;
    }
    for (std::size_t i = 0U; i < objects.size(); ++i) {
      if (objects[i] != nullptr) {
        objects[i]->OnWaitPulseMissedLocked(PulseEpochAt(i));
        PulseEpochAt(i) = objects[i]->PulseEpochLocked();
      }
    }
  }

  void MarkAcquiredLocked(std::size_t index) noexcept {
    if (index < max_wait_objects) {
      acquired_mask |= (1ULL << index);
    }
    if (active && index < objects.size() && objects[index] != nullptr) {
      PulseEpochAt(index) = objects[index]->PulseEpochLocked();
    }
  }

  void EndLocked(WaitCoordinator::WakeBatch* relay_batch = nullptr) noexcept {
    if (!active) {
      return;
    }
    const bool was_woken = node.woken.load(std::memory_order_relaxed);
    for (std::size_t i = 0U; i < objects.size(); ++i) {
      if (objects[i] != nullptr) {
        objects[i]->UnlinkWaiterLocked(&LinkAt(i));
        objects[i]->OnWaitPulseMissedLocked(PulseEpochAt(i));
        objects[i]->OnWaitEndLocked();
      }
    }
    if (owner_thread != nullptr) {
      owner_thread->DetachActiveWaiterLocked(&node);
    }
    if (coord != nullptr) {
      coord->UnregisterWaiterLocked(&node);
      coord->ReleaseParkStateLocked(node.park);
      node.park = nullptr;

      // Relay wakeup to the next waiter if this waiter was woken on a still-signaled object that
      // it did not acquire (e.g. timeout, User APC, alert, cancel, or WaitAny acquiring another
      // object in the wait array). Prevents any lost wakeup under targeted Wake-One signaling.
      if (was_woken) {
        for (std::size_t i = 0U; i < objects.size(); ++i) {
          if ((acquired_mask & (1ULL << i)) != 0ULL || objects[i] == nullptr) {
            continue;
          }
          if (objects[i]->HasWaitersLocked() &&
              objects[i]->IsSignaledLocked(0U, /*entered_wait=*/false, 0U)) {
            (void)coord->WakeObjectLocked(objects[i], 1U, relay_batch);
          }
        }
      }
    }
    active = false;
  }

  ~WaitRegistration() noexcept { EndLocked(); }

  WaitRegistration(const WaitRegistration&) = delete;
  WaitRegistration& operator=(const WaitRegistration&) = delete;
};

// ============================================================================
// WaitCoordinator
// ============================================================================

WaitCoordinator& WaitCoordinator::Fallback() noexcept {
  static WaitCoordinator fallback_coordinator;
  return fallback_coordinator;
}

std::size_t WaitCoordinator::HashWaitKey(const void* key) noexcept {
  const auto raw = reinterpret_cast<std::uintptr_t>(key);
  const std::uintptr_t mixed = (raw >> 4U) ^ (raw >> 11U) ^ (raw & 0xFU);
  return static_cast<std::size_t>(mixed & (key_bucket_count - 1U));
}

WaiterParkState* WaitCoordinator::AcquireParkStateLocked() {
  if (free_parks_head_ != nullptr) {
    WaiterParkState* const park = free_parks_head_;
    free_parks_head_ = park->next_free;
    park->next_free = nullptr;
    return park;
  }
  park_pool_.emplace_back();
  return &park_pool_.back();
}

void WaitCoordinator::ReleaseParkStateLocked(WaiterParkState* park) noexcept {
  if (park != nullptr) {
    park->next_free = free_parks_head_;
    free_parks_head_ = park;
  }
}

void WaitCoordinator::RegisterWaiterLocked(WaiterNode* node) noexcept {
  if (node == nullptr || node->registered_all) {
    return;
  }
  node->all_prev = all_waiters_tail_;
  node->all_next = nullptr;
  if (all_waiters_tail_ != nullptr) {
    all_waiters_tail_->all_next = node;
  } else {
    all_waiters_head_ = node;
  }
  all_waiters_tail_ = node;
  node->registered_all = true;
}

void WaitCoordinator::UnregisterWaiterLocked(WaiterNode* node) noexcept {
  if (node == nullptr || !node->registered_all) {
    return;
  }
  if (node->all_prev != nullptr) {
    node->all_prev->all_next = node->all_next;
  } else {
    all_waiters_head_ = node->all_next;
  }
  if (node->all_next != nullptr) {
    node->all_next->all_prev = node->all_prev;
  } else {
    all_waiters_tail_ = node->all_prev;
  }
  node->all_prev = nullptr;
  node->all_next = nullptr;
  node->registered_all = false;
}

void WaitCoordinator::RegisterKeyedWaiterLocked(const void* key, WaiterNode* node) noexcept {
  if (key == nullptr || node == nullptr || node->registered_key) {
    return;
  }
  KeyBucket& bucket = key_buckets_[HashWaitKey(key)];
  node->wait_key = key;
  node->key_prev = bucket.tail;
  node->key_next = nullptr;
  if (bucket.tail != nullptr) {
    bucket.tail->key_next = node;
  } else {
    bucket.head = node;
  }
  bucket.tail = node;
  node->registered_key = true;
}

void WaitCoordinator::UnregisterKeyedWaiterLocked(WaiterNode* node) noexcept {
  if (node == nullptr || !node->registered_key) {
    return;
  }
  KeyBucket& bucket = key_buckets_[HashWaitKey(node->wait_key)];
  if (node->key_prev != nullptr) {
    node->key_prev->key_next = node->key_next;
  } else {
    bucket.head = node->key_next;
  }
  if (node->key_next != nullptr) {
    node->key_next->key_prev = node->key_prev;
  } else {
    bucket.tail = node->key_prev;
  }
  node->key_prev = nullptr;
  node->key_next = nullptr;
  node->wait_key = nullptr;
  node->registered_key = false;
}

void WaitCoordinator::ParkLocked(std::unique_lock<std::mutex>& lock, WaiterNode* node,
                                 bool has_timeout, std::chrono::steady_clock::time_point deadline,
                                 WakeBatch* pre_park_wakes) noexcept {
  if (node == nullptr || node->park == nullptr) {
    return;
  }
  node->woken.store(false, std::memory_order_release);
  WaiterParkState* const park = node->park;

  lock.unlock();
  if (pre_park_wakes != nullptr) {
    pre_park_wakes->Flush();
  }
  {
    std::unique_lock park_lock(park->mutex);
    const auto wake_pred = [node]() noexcept {
      return node->woken.load(std::memory_order_acquire);
    };
    if (!wake_pred()) {
      if (has_timeout) {
        (void)park->cv.wait_until(park_lock, deadline, wake_pred);
      } else {
        park->cv.wait(park_lock, wake_pred);
      }
    }
  }
  lock.lock();
}

bool WaitCoordinator::WakeNodeLocked(WaiterNode* node, WakeBatch* batch) noexcept {
  if (node == nullptr || node->park == nullptr) {
    return false;
  }
  if (node->woken.load(std::memory_order_relaxed)) {
    return false;
  }
  WaiterParkState* const park = node->park;
  {
    std::scoped_lock park_lock(park->mutex);
    node->woken.store(true, std::memory_order_release);
  }
  targeted_wake_count_.fetch_add(1U, std::memory_order_relaxed);
  if (batch != nullptr) {
    batch->Push(park);
  } else {
    park->cv.notify_one();
  }
  return true;
}

std::uint32_t WaitCoordinator::WakeObjectLocked(XObject* object, std::uint32_t max_non_wait_all,
                                                WakeBatch* batch) noexcept {
  if (object == nullptr || max_non_wait_all == 0U) {
    return 0U;
  }
  WaitObjectLink* link = object->waiter_list_head_locked();
  if (link == nullptr) {
    return 0U;
  }
  const bool wake_all = (max_non_wait_all == std::numeric_limits<std::uint32_t>::max());
  std::uint32_t non_wait_all_remaining = max_non_wait_all;
  std::uint32_t woken = 0U;
  for (; link != nullptr; link = link->next) {
    WaiterNode* const node = link->waiter;
    if (node == nullptr) {
      continue;
    }
    if (wake_all || node->is_wait_all) {
      // Broadcast wakes all waiters; WaitAll waiters may fail on sibling objects so wake them
      // without spending the WaitAny budget.
      if (WakeNodeLocked(node, batch)) {
        ++woken;
      }
    } else if (non_wait_all_remaining > 0U) {
      if (WakeNodeLocked(node, batch)) {
        ++woken;
        --non_wait_all_remaining;
        if (non_wait_all_remaining == 0U) {
          break;
        }
      }
    }
  }
  return woken;
}

std::uint32_t WaitCoordinator::WakeObjectUsingActiveBatchLocked(
    XObject* object, std::uint32_t max_non_wait_all) noexcept {
  return WakeObjectLocked(object, max_non_wait_all, active_wake_batch_);
}

std::uint32_t WaitCoordinator::WakeKeyLocked(const void* key, std::uint32_t max_count,
                                             WakeBatch* batch) noexcept {
  if (key == nullptr || max_count == 0U) {
    return 0U;
  }
  const KeyBucket& bucket = key_buckets_[HashWaitKey(key)];
  std::uint32_t woken = 0U;
  for (WaiterNode* node = bucket.head; node != nullptr; node = node->key_next) {
    if (node->wait_key != key) {
      continue;
    }
    if (WakeNodeLocked(node, batch)) {
      ++woken;
      if (woken >= max_count) {
        break;
      }
    }
  }
  return woken;
}

WaiterNode* WaitCoordinator::SelectAndWakeOneKeyedWaiterLocked(const void* key,
                                                               WakeBatch* batch) noexcept {
  if (key == nullptr) {
    return nullptr;
  }
  const KeyBucket& bucket = key_buckets_[HashWaitKey(key)];
  for (WaiterNode* node = bucket.head; node != nullptr; node = node->key_next) {
    if (node->wait_key != key) {
      continue;
    }
    (void)WakeNodeLocked(node, batch);
    return node;
  }
  return nullptr;
}

void WaitCoordinator::NotifyAllLocked(WakeBatch* batch) noexcept {
  ++epoch_;
  broadcast_wake_count_.fetch_add(1U, std::memory_order_relaxed);
  for (WaiterNode* node = all_waiters_head_; node != nullptr; node = node->all_next) {
    (void)WakeNodeLocked(node, batch);
  }
  if (batch == nullptr) {
    cv_.notify_all();
  }
}

void WaitCoordinator::NotifyAll() noexcept {
  WakeBatch batch;
  {
    std::scoped_lock lock(mutex_);
    NotifyAllLocked(&batch);
  }
  batch.Flush();
  cv_.notify_all();
}

// ============================================================================
// XObject
// ============================================================================

XObject::XObject(KernelState* kernel_state, ObjectType type) noexcept
    : kernel_state_(kernel_state), type_(type) {}

XObject::~XObject() = default;

void XObject::Retain() noexcept {
  pointer_ref_count_.fetch_add(1, std::memory_order_relaxed);
}

bool XObject::TryRetain() noexcept {
  std::int32_t count = pointer_ref_count_.load(std::memory_order_acquire);
  while (count > 0) {
    if (pointer_ref_count_.compare_exchange_weak(count, count + 1, std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void XObject::Release() noexcept {
  if (pointer_ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete this;
  }
}

void XObject::RetainHandle() noexcept {
  handle_ref_count_.fetch_add(1, std::memory_order_seq_cst);
  Retain();
}

void XObject::ReleaseHandle() noexcept {
  const std::int32_t prev = handle_ref_count_.fetch_sub(1, std::memory_order_seq_cst);
  if (prev == 1) {
    OnAllHandlesClosed();
  }
  Release();
}

void XObject::RetainPointerReference() noexcept {
  guest_pointer_ref_count_.fetch_add(1, std::memory_order_seq_cst);
  Retain();
}

bool XObject::ReleasePointerReference() noexcept {
  std::int32_t cur = guest_pointer_ref_count_.load(std::memory_order_seq_cst);
  while (cur > 0) {
    if (guest_pointer_ref_count_.compare_exchange_weak(cur, cur - 1, std::memory_order_seq_cst,
                                                       std::memory_order_seq_cst)) {
      if (cur == 1) {
        OnPointerReferencesZero();
      }
      Release();
      return true;
    }
  }
  return false;
}

void XObject::DrainGuestPointerReferencesForShutdown() noexcept {
  const std::int32_t leaked = guest_pointer_ref_count_.exchange(0, std::memory_order_seq_cst);
  for (std::int32_t i = 0; i < leaked; ++i) {
    Release();
  }
}

WaitCoordinator& XObject::wait_coordinator() const noexcept {
  if (kernel_state_ != nullptr) {
    return kernel_state_->wait_coordinator();
  }
  return WaitCoordinator::Fallback();
}

std::string XObject::name() const {
  std::scoped_lock lock(name_mutex_);
  return name_;
}

void XObject::set_name(std::string name) {
  std::scoped_lock lock(name_mutex_);
  name_ = std::move(name);
}

void XObject::SyncGuestSignalState(std::int32_t signal_state) const noexcept {
  const std::uint32_t guest_ptr = guest_object_ptr_.load(std::memory_order_acquire);
  if (guest_ptr == 0U || kernel_state_ == nullptr) {
    return;
  }
  memory::Memory* mem = kernel_state_->memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return;
  }
  constexpr std::uint64_t k_signal_state_offset = 4ULL;
  const std::uint64_t field_addr64 = static_cast<std::uint64_t>(guest_ptr) + k_signal_state_offset;
  if (field_addr64 + sizeof(std::uint32_t) > 0x100000000ULL) {
    return;
  }
  const auto field_addr = static_cast<std::uint32_t>(field_addr64);
  if (memory::Memory::OverlapsMmioWindow(field_addr, sizeof(std::uint32_t))) {
    return;
  }
  const auto& spt = mem->shadow_page_table();
  if (!spt.LoadAddress(field_addr).IsWritable() ||
      !spt.LoadAddress(field_addr + static_cast<std::uint32_t>(sizeof(std::uint32_t)) - 1U)
           .IsWritable()) {
    return;
  }
  if ((field_addr & 3U) == 0U) {
    auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(field_addr));
    std::atomic_ref<std::uint32_t>(*host_word)
        .store(std::byteswap(static_cast<std::uint32_t>(signal_state)), std::memory_order_release);
    if (memory::Memory::IsPhysicalMirrorAddress(field_addr)) {
      mem->dirty_tracker().MarkPhysicalAddressDirty(
          memory::Memory::PhysicalMirrorToPhysical(field_addr));
    }
  } else {
    mem->Write<std::uint32_t>(field_addr, static_cast<std::uint32_t>(signal_state));
    std::atomic_thread_fence(std::memory_order_release);
  }
}

std::uint32_t XObject::CurrentWaiterThreadId() noexcept {
  if (XThread* current = XThread::GetCurrentThread(); current != nullptr) {
    return current->thread_id();
  }
  thread_local const std::uint32_t host_waiter_id =
      g_next_host_waiter_id.fetch_add(1U, std::memory_order_relaxed);
  return host_waiter_id;
}

void XObject::LinkWaiterLocked(WaitObjectLink* link) noexcept {
  if (link == nullptr || link->linked) {
    return;
  }
  link->prev = waiter_list_tail_;
  link->next = nullptr;
  if (waiter_list_tail_ != nullptr) {
    waiter_list_tail_->next = link;
  } else {
    waiter_list_head_ = link;
  }
  waiter_list_tail_ = link;
  link->linked = true;
}

void XObject::UnlinkWaiterLocked(WaitObjectLink* link) noexcept {
  if (link == nullptr || !link->linked) {
    return;
  }
  if (link->prev != nullptr) {
    link->prev->next = link->next;
  } else {
    waiter_list_head_ = link->next;
  }
  if (link->next != nullptr) {
    link->next->prev = link->prev;
  } else {
    waiter_list_tail_ = link->prev;
  }
  link->prev = nullptr;
  link->next = nullptr;
  link->linked = false;
}

std::uint32_t XObject::CountWokenNonWaitAllWaitersLocked() const noexcept {
  std::uint32_t count = 0U;
  for (const WaitObjectLink* link = waiter_list_head_; link != nullptr; link = link->next) {
    if (link->waiter != nullptr && !link->waiter->is_wait_all &&
        link->waiter->woken.load(std::memory_order_relaxed)) {
      ++count;
    }
  }
  return count;
}

bool XObject::ShouldDeferBargeToWokenWaiterLocked(std::uint32_t waiter_thread_id) const noexcept {
  const std::uint32_t woken_waiters = CountWokenNonWaitAllWaitersLocked();
  if (woken_waiters == 0U) {
    return false;
  }
  switch (type_) {
    case ObjectType::kEvent:
    case ObjectType::kTimer: {
      const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      return (cur & k_fast_manual_reset_bit) == 0ULL;
    }
    case ObjectType::kSemaphore: {
      const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      if ((cur & k_fast_sem_init_bit) == 0ULL) {
        return false;
      }
      const auto count = static_cast<std::uint32_t>(cur & k_fast_sem_count_mask);
      return count <= woken_waiters;
    }
    case ObjectType::kMutant: {
      const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      const auto rec =
          static_cast<std::uint32_t>((cur & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
      const auto owner = static_cast<std::uint32_t>(cur & k_fast_mutant_owner_mask);
      // Never block recursive re-entry by the current owner; defer only when unowned and a woken
      // FIFO waiter is already waking up to take ownership.
      return rec == 0U && owner != waiter_thread_id;
    }
    default:
      return false;
  }
}

bool XObject::IsSignaledLocked(std::uint32_t /*waiter_thread_id*/, bool /*entered_wait*/,
                               std::uint64_t /*wait_start_pulse_epoch*/) const noexcept {
  return true;
}

WaitAcquireResult XObject::TryAcquireLocked(std::uint32_t /*waiter_thread_id*/,
                                            bool /*entered_wait*/,
                                            std::uint64_t /*wait_start_pulse_epoch*/) noexcept {
  return WaitAcquireResult::kAcquired;
}

bool XObject::IsSignaled() const noexcept {
  switch (type_) {
    case ObjectType::kEvent:
    case ObjectType::kTimer: {
      const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      if ((cur & k_fast_init_bit) != 0ULL) {
        return (cur & k_fast_signaled_bit) != 0ULL;
      }
      break;
    }
    case ObjectType::kSemaphore: {
      const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      if ((cur & k_fast_sem_init_bit) != 0ULL) {
        return (cur & k_fast_sem_count_mask) > 0ULL;
      }
      break;
    }
    case ObjectType::kMutant: {
      const std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      const auto rec =
          static_cast<std::uint32_t>((cur & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
      if (rec < k_fast_mutant_rec_overflow) {
        const auto owner = static_cast<std::uint32_t>(cur & k_fast_mutant_owner_mask);
        return rec == 0U || owner == CurrentWaiterThreadId();
      }
      break;
    }
    case ObjectType::kThread:
      return static_cast<const XThread*>(this)->is_terminated();
    default:
      break;
  }
  WaitCoordinator& coord = wait_coordinator();
  std::scoped_lock lock(coord.mutex());
  return IsSignaledLocked(CurrentWaiterThreadId(), /*entered_wait=*/false, 0U);
}

std::optional<std::uint32_t> XObject::TryFastWaitNoLock(bool poll_only,
                                                        std::uint32_t waiter_thread_id) noexcept {
  switch (type_) {
    case ObjectType::kEvent:
    case ObjectType::kTimer: {
      std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      if ((cur & k_fast_init_bit) == 0ULL) {
        return std::nullopt;
      }
      if ((cur & (k_fast_signaled_bit | k_fast_manual_reset_bit)) ==
          (k_fast_signaled_bit | k_fast_manual_reset_bit)) {
        return x_status_wait_0;
      }
      while ((cur & k_fast_pin_mask) == 0ULL && (cur & k_fast_signaled_bit) != 0ULL) {
        if ((cur & k_fast_manual_reset_bit) != 0ULL) {
          return x_status_wait_0;
        }
        // Serialize guest-bound auto-reset acquisitions through WaitCoordinator::mutex() so
        // DISPATCHER_HEADER::SignalState (+0x04) updates atomically with fast_state_.
        if (guest_object_ptr_.load(std::memory_order_acquire) != 0U) {
          return std::nullopt;
        }
        if (fast_state_.compare_exchange_weak(cur, cur & ~k_fast_signaled_bit,
                                              std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
          return x_status_wait_0;
        }
      }
      if (poll_only && (cur & k_fast_signaled_bit) == 0ULL) {
        return x_status_timeout;
      }
      return std::nullopt;
    }
    case ObjectType::kSemaphore: {
      std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      if ((cur & k_fast_sem_init_bit) == 0ULL) {
        return std::nullopt;
      }
      while ((cur & k_fast_pin_mask) == 0ULL) {
        const auto count = static_cast<std::uint32_t>(cur & k_fast_sem_count_mask);
        if (count == 0U) {
          return poll_only ? std::optional<std::uint32_t>(x_status_timeout) : std::nullopt;
        }
        if (guest_object_ptr_.load(std::memory_order_acquire) != 0U) {
          return std::nullopt;
        }
        if (fast_state_.compare_exchange_weak(cur, cur - 1ULL, std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
          return x_status_wait_0;
        }
      }
      if (poll_only && (cur & k_fast_sem_count_mask) == 0ULL) {
        return x_status_timeout;
      }
      return std::nullopt;
    }
    case ObjectType::kMutant: {
      std::uint64_t cur = fast_state_.load(std::memory_order_acquire);
      while ((cur & k_fast_pin_mask) == 0ULL) {
        if ((cur & k_fast_mutant_abandoned_bit) != 0ULL) {
          return std::nullopt;
        }
        const auto owner = static_cast<std::uint32_t>(cur & k_fast_mutant_owner_mask);
        const auto rec =
            static_cast<std::uint32_t>((cur & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
        if (rec == 0U) {
          if (guest_object_ptr_.load(std::memory_order_acquire) != 0U) {
            return std::nullopt;
          }
          const std::uint64_t desired =
              (1ULL << k_fast_mutant_rec_shift) | static_cast<std::uint64_t>(waiter_thread_id);
          if (fast_state_.compare_exchange_weak(cur, desired, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
            return x_status_wait_0;
          }
          continue;
        }
        if (owner == waiter_thread_id) {
          if (guest_object_ptr_.load(std::memory_order_acquire) != 0U) {
            return std::nullopt;
          }
          if (rec >= k_fast_mutant_rec_overflow - 1U) {
            return std::nullopt;
          }
          const std::uint64_t desired = cur + (1ULL << k_fast_mutant_rec_shift);
          if (fast_state_.compare_exchange_weak(cur, desired, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
            return x_status_wait_0;
          }
          continue;
        }
        return poll_only ? std::optional<std::uint32_t>(x_status_timeout) : std::nullopt;
      }
      if (poll_only) {
        const auto owner = static_cast<std::uint32_t>(cur & k_fast_mutant_owner_mask);
        const auto rec =
            static_cast<std::uint32_t>((cur & k_fast_mutant_rec_mask) >> k_fast_mutant_rec_shift);
        if (rec > 0U && owner != waiter_thread_id) {
          return x_status_timeout;
        }
      }
      return std::nullopt;
    }
    case ObjectType::kThread: {
      if (static_cast<const XThread*>(this)->is_terminated()) {
        return x_status_wait_0;
      }
      return poll_only ? std::optional<std::uint32_t>(x_status_timeout) : std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

std::uint32_t XObject::Wait(std::optional<std::uint64_t> timeout_ns, bool alertable,
                            std::uint8_t wait_mode) {
  if (!IsWaitable()) {
    return x_status_invalid_parameter;
  }

  // Lock-free fast path for already-signaled objects or non-blocking timeout == 0 polls when no
  // APCs, alerts, or termination are pending (eliminates WaitCoordinator::mutex() contention!).
  XThread* current_thread = XThread::GetCurrentThread();
  bool can_fast_wait = true;
  if (current_thread != nullptr) {
    if (current_thread->IsTerminationRequested()) {
      return x_status_cancelled;
    }
    const KernelState* ks = current_thread->kernel_state();
    if (ks != nullptr && (ks->IsTitleTerminationRequested() || ks->IsShuttingDown())) {
      return x_status_cancelled;
    }
    if (current_thread->HasPendingApcsFast() || (alertable && current_thread->IsAlertedFast())) {
      can_fast_wait = false;
    }
  }
  if (can_fast_wait) {
    const bool poll_only = timeout_ns.has_value() && (*timeout_ns == 0ULL);
    if (const auto fast_status = TryFastWaitNoLock(poll_only, CurrentWaiterThreadId());
        fast_status.has_value()) {
      return *fast_status;
    }
  }

  XObject* single = this;
  return WaitMultiple(std::span<XObject* const>(&single, 1U), /*wait_all=*/false, timeout_ns,
                      alertable, wait_mode);
}

std::uint32_t XObject::WaitMultiple(std::span<XObject* const> objects, bool wait_all,
                                    std::optional<std::uint64_t> timeout_ns, bool alertable,
                                    std::uint8_t wait_mode) {
  if (objects.empty() || objects.size() > max_wait_objects) {
    return x_status_invalid_parameter;
  }

  for (std::size_t i = 0U; i < objects.size(); ++i) {
    if (objects[i] == nullptr || !objects[i]->IsWaitable()) {
      return x_status_invalid_parameter;
    }
    if (wait_all) {
      for (std::size_t j = i + 1U; j < objects.size(); ++j) {
        if (objects[i] == objects[j]) {
          return x_status_invalid_parameter;
        }
      }
    }
  }

  if (objects.size() == 1U && !wait_all) {
    XThread* current_thread = XThread::GetCurrentThread();
    bool can_fast_wait = true;
    if (current_thread != nullptr) {
      if (current_thread->IsTerminationRequested()) {
        return x_status_cancelled;
      }
      const KernelState* ks = current_thread->kernel_state();
      if (ks != nullptr && (ks->IsTitleTerminationRequested() || ks->IsShuttingDown())) {
        return x_status_cancelled;
      }
      if (current_thread->HasPendingApcsFast() || (alertable && current_thread->IsAlertedFast())) {
        can_fast_wait = false;
      }
    }
    if (can_fast_wait) {
      const bool poll_only = timeout_ns.has_value() && (*timeout_ns == 0ULL);
      if (const auto fast_status =
              objects[0]->TryFastWaitNoLock(poll_only, CurrentWaiterThreadId());
          fast_status.has_value()) {
        return *fast_status;
      }
    }
  }

  WaitCoordinator& coord = objects[0]->wait_coordinator();
  WaitCoordinator::WakeBatch relay_batch;
  std::unique_lock lock(coord.mutex());
  return WaitMultipleLocked(lock, coord, objects, wait_all, timeout_ns, alertable, wait_mode,
                            /*pre_registered=*/nullptr, &relay_batch);
}

std::uint32_t XObject::SignalAndWait(XObject* signal_object, XObject* wait_object,
                                     std::optional<std::uint64_t> timeout_ns, bool alertable,
                                     std::uint8_t wait_mode) {
  if (signal_object == nullptr || wait_object == nullptr || !wait_object->IsWaitable()) {
    return x_status_invalid_parameter;
  }

  WaitCoordinator& sig_coord = signal_object->wait_coordinator();
  WaitCoordinator& wait_coord = wait_object->wait_coordinator();
  XObject* wait_single = wait_object;
  const std::span<XObject* const> wait_span(&wait_single, 1U);
  XThread* current_thread = XThread::GetCurrentThread();

  struct ScopedSinglePin {
    XObject* obj = nullptr;
    explicit ScopedSinglePin(XObject* o) noexcept : obj(o) {
      if (obj != nullptr) {
        obj->PinFastStateLocked();
      }
    }
    ~ScopedSinglePin() noexcept {
      if (obj != nullptr) {
        obj->UnpinFastStateLocked();
      }
    }
    ScopedSinglePin(const ScopedSinglePin&) = delete;
    ScopedSinglePin& operator=(const ScopedSinglePin&) = delete;
  };

  if (&sig_coord == &wait_coord) {
    WaitCoordinator::WakeBatch wake_batch;
    std::unique_lock lock(wait_coord.mutex());
    // Pre-register waiter BEFORE signaling under the shared WaitCoordinator lock so a woken peer
    // thread calling Pulse()/Set() (even across a subsequent kernel APC delivery unlock) can never
    // observe active_waiters_ == 0 and lose the wakeup.
    ScopedSinglePin pin(wait_object);
    WaitRegistration reg(wait_span);
    reg.BeginLocked(wait_coord, current_thread, /*is_wait_all=*/false);
    wait_coord.SetActiveWakeBatchLocked(&wake_batch);
    const std::uint32_t sig_status = signal_object->SignalForWaitLocked();
    wait_coord.SetActiveWakeBatchLocked(nullptr);
    if (sig_status != x_status_success) {
      reg.EndLocked(&wake_batch);
      return sig_status;
    }
    return WaitMultipleLocked(lock, wait_coord, wait_span, /*wait_all=*/false, timeout_ns,
                              alertable, wait_mode, &reg, &wake_batch);
  }

  WaitCoordinator::WakeBatch wait_batch;
  std::unique_lock wait_lock(wait_coord.mutex());
  ScopedSinglePin pin(wait_object);
  WaitRegistration reg(wait_span);
  reg.BeginLocked(wait_coord, current_thread, /*is_wait_all=*/false);
  wait_lock.unlock();

  std::uint32_t sig_status = x_status_success;
  {
    WaitCoordinator::WakeBatch sig_batch;
    std::scoped_lock sig_lock(sig_coord.mutex());
    sig_coord.SetActiveWakeBatchLocked(&sig_batch);
    sig_status = signal_object->SignalForWaitLocked();
    sig_coord.SetActiveWakeBatchLocked(nullptr);
  }

  wait_lock.lock();
  if (sig_status != x_status_success) {
    reg.EndLocked(&wait_batch);
    return sig_status;
  }
  return WaitMultipleLocked(wait_lock, wait_coord, wait_span, /*wait_all=*/false, timeout_ns,
                            alertable, wait_mode, &reg, &wait_batch);
}

std::uint32_t XObject::WaitMultipleLocked(std::unique_lock<std::mutex>& lock,
                                          WaitCoordinator& coord, std::span<XObject* const> objects,
                                          bool wait_all, std::optional<std::uint64_t> timeout_ns,
                                          bool alertable, std::uint8_t wait_mode,
                                          WaitRegistration* pre_registered,
                                          WaitCoordinator::WakeBatch* wake_batch) {
  XThread* current_thread = XThread::GetCurrentThread();
  const std::uint32_t waiter_id = CurrentWaiterThreadId();
  const bool deliver_user_apcs = alertable && (wait_mode != 0U);

  const bool has_timeout = timeout_ns.has_value();
  const bool poll_only = has_timeout && (*timeout_ns == 0ULL);
  const auto deadline = (has_timeout && !poll_only) ? ComputeSafeDeadline(*timeout_ns)
                                                    : std::chrono::steady_clock::time_point{};

  const auto is_guest_terminating = [current_thread]() noexcept {
    if (current_thread == nullptr) {
      return false;
    }
    if (current_thread->IsTerminationRequested()) {
      return true;
    }
    const KernelState* ks = current_thread->kernel_state();
    return ks != nullptr && (ks->IsTitleTerminationRequested() || ks->IsShuttingDown());
  };

  // Pin all waited objects' fast_state_ under coord.mutex() so lock-free Set()/Reset()/Release()
  // fast paths serialize through coord.mutex() across WaitAll evaluation and waiter registration.
  struct ScopedObjectPins {
    std::span<XObject* const> objs;
    bool pinned = false;

    explicit ScopedObjectPins(std::span<XObject* const> list) noexcept : objs(list) {
      for (XObject* obj : objs) {
        if (obj != nullptr) {
          obj->PinFastStateLocked();
        }
      }
      pinned = true;
    }

    void UnpinLocked() noexcept {
      if (!pinned) {
        return;
      }
      for (XObject* obj : objs) {
        if (obj != nullptr) {
          obj->UnpinFastStateLocked();
        }
      }
      pinned = false;
    }

    ~ScopedObjectPins() noexcept { UnpinLocked(); }

    ScopedObjectPins(const ScopedObjectPins&) = delete;
    ScopedObjectPins& operator=(const ScopedObjectPins&) = delete;
  };

  ScopedObjectPins object_pins(objects);

  WaitRegistration local_reg(objects);
  WaitRegistration& reg = (pre_registered != nullptr) ? *pre_registered : local_reg;
  bool entered_wait = reg.active;

  const auto finish_locked = [&](std::uint32_t status) noexcept {
    reg.EndLocked(wake_batch);
    object_pins.UnpinLocked();
    return status;
  };

  while (true) {
    // 1. Strict NT APC gating (`[KRN-NEW-04]`):
    //    - Special Kernel APCs (`apc_mode == 0 && routine == 0`) execute at PASSIVE_LEVEL even
    //      inside `KeEnterCriticalRegion()` (`kernel_apc_disable_ > 0`) as long as
    //      `special_apc_disable_ == 0`, without aborting the wait with STATUS_USER_APC and while
    //      preserving `reg` registration so no concurrent Pulse() is dropped across unlock.
    //    - Normal Kernel APCs (`apc_mode == 0 && routine != 0`) execute at PASSIVE_LEVEL when
    //      `kernel_apc_disable_ == 0 && special_apc_disable_ == 0`.
    //    - User APCs (`apc_mode != 0`) execute ONLY on alertable waits outside critical regions
    //      and return STATUS_USER_APC.
    if (current_thread != nullptr) {
      if (current_thread->HasDeliverableKernelApcsLocked()) {
        lock.unlock();
        if (wake_batch != nullptr) {
          wake_batch->Flush();
        }
        try {
          (void)current_thread->DeliverPendingApcs(/*include_user_apcs=*/false);
          lock.lock();
        } catch (...) {
          lock.lock();
          reg.EndLocked(wake_batch);
          object_pins.UnpinLocked();
          throw;
        }
        continue;
      }
      if (deliver_user_apcs && current_thread->HasDeliverableUserApcsLocked()) {
        reg.EndLocked(wake_batch);
        object_pins.UnpinLocked();
        lock.unlock();
        if (wake_batch != nullptr) {
          wake_batch->Flush();
        }
        (void)current_thread->DeliverPendingApcs(/*include_user_apcs=*/true);
        return x_status_user_apc;
      }
    }
    if (alertable && current_thread != nullptr && current_thread->ConsumeAlertedLocked()) {
      return finish_locked(x_status_alerted);
    }

    // 2. Clean cancellation when KernelState::Shutdown() / RequestTitleTermination() /
    //    Terminate() wakes a waiting guest thread.
    if (is_guest_terminating()) {
      return finish_locked(x_status_cancelled);
    }

    // 3. Evaluate object readiness atomically under WaitCoordinator::mutex().
    if (!wait_all) {
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        if (!entered_wait && !poll_only &&
            objects[i]->ShouldDeferBargeToWokenWaiterLocked(waiter_id)) {
          continue;
        }
        const std::uint64_t start_pulse = entered_wait ? reg.PulseEpochAt(i) : 0U;
        if (objects[i]->IsSignaledLocked(waiter_id, entered_wait, start_pulse)) {
          const WaitAcquireResult acq =
              objects[i]->TryAcquireLocked(waiter_id, entered_wait, start_pulse);
          if (acq == WaitAcquireResult::kAbandoned) {
            reg.MarkAcquiredLocked(i);
            return finish_locked(x_status_abandoned_wait_0 + static_cast<std::uint32_t>(i));
          }
          if (acq == WaitAcquireResult::kAcquired) {
            reg.MarkAcquiredLocked(i);
            return finish_locked(x_status_wait_0 + static_cast<std::uint32_t>(i));
          }
        }
      }
    } else {
      bool all_ready = true;
      for (std::size_t i = 0U; i < objects.size(); ++i) {
        if (!entered_wait && !poll_only &&
            objects[i]->ShouldDeferBargeToWokenWaiterLocked(waiter_id)) {
          all_ready = false;
          break;
        }
        const std::uint64_t start_pulse = entered_wait ? reg.PulseEpochAt(i) : 0U;
        if (!objects[i]->IsSignaledLocked(waiter_id, entered_wait, start_pulse)) {
          all_ready = false;
          break;
        }
      }
      if (all_ready) {
        bool any_abandoned = false;
        for (std::size_t i = 0U; i < objects.size(); ++i) {
          const std::uint64_t start_pulse = entered_wait ? reg.PulseEpochAt(i) : 0U;
          const WaitAcquireResult acq =
              objects[i]->TryAcquireLocked(waiter_id, entered_wait, start_pulse);
          reg.MarkAcquiredLocked(i);
          if (acq == WaitAcquireResult::kAbandoned) {
            any_abandoned = true;
          }
        }
        return finish_locked(any_abandoned ? x_status_abandoned_wait_0 : x_status_wait_0);
      }
    }

    // 4. Non-blocking poll or expired deadline.
    if (poll_only) {
      return finish_locked(x_status_timeout);
    }
    if (has_timeout && std::chrono::steady_clock::now() >= deadline) {
      return finish_locked(x_status_timeout);
    }

    // 5. Register as an active targeted waiter on first block, or expire any observed pulses before
    //    re-sleeping so a failed WaitAll never leaks stale pulse tickets across future wakeups.
    if (!entered_wait) {
      reg.BeginLocked(coord, current_thread, wait_all);
      entered_wait = true;
    } else {
      reg.RefreshPulseEpochsLocked();
    }

    // Park strictly on THIS waiter's dedicated WaiterParkState CV (zero global notify_all!).
    coord.ParkLocked(lock, &reg.node, has_timeout, deadline, wake_batch);
  }
}

}  // namespace xello::kernel
