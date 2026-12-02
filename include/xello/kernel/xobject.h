// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace xello::kernel {

class KernelState;
class XThread;

// ============================================================================
// Standard Xbox 360 / Windows NT Status Codes & Handle Sentinels
// ============================================================================

inline constexpr std::uint32_t x_status_success = 0x00000000U;
inline constexpr std::uint32_t x_status_wait_0 = 0x00000000U;
inline constexpr std::uint32_t x_status_abandoned_wait_0 = 0x00000080U;
inline constexpr std::uint32_t x_status_user_apc = 0x000000C0U;
inline constexpr std::uint32_t x_status_alerted = 0x00000101U;
inline constexpr std::uint32_t x_status_timeout = 0x00000102U;
inline constexpr std::uint32_t x_status_pending = 0x00000103U;

inline constexpr std::uint32_t x_status_unsuccessful = 0xC0000001U;
inline constexpr std::uint32_t x_status_not_implemented = 0xC0000002U;
inline constexpr std::uint32_t x_status_invalid_handle = 0xC0000008U;
inline constexpr std::uint32_t x_status_invalid_parameter = 0xC000000DU;
inline constexpr std::uint32_t x_status_no_such_file = 0xC000000FU;
inline constexpr std::uint32_t x_status_end_of_file = 0xC0000011U;
inline constexpr std::uint32_t x_status_no_memory = 0xC0000017U;
inline constexpr std::uint32_t x_status_access_denied = 0xC0000022U;
inline constexpr std::uint32_t x_status_buffer_too_small = 0xC0000023U;
inline constexpr std::uint32_t x_status_object_type_mismatch = 0xC0000024U;
inline constexpr std::uint32_t x_status_object_name_not_found = 0xC0000034U;
inline constexpr std::uint32_t x_status_object_name_collision = 0xC0000035U;
inline constexpr std::uint32_t x_status_mutant_not_owned = 0xC0000046U;
inline constexpr std::uint32_t x_status_semaphore_limit_exceeded = 0xC0000047U;
inline constexpr std::uint32_t x_status_cancelled = 0xC0000120U;

inline constexpr std::uint32_t x_invalid_handle_value = 0xFFFFFFFFU;
inline constexpr std::uint32_t x_current_thread_handle = 0xFFFFFFFEU;
inline constexpr std::uint32_t x_current_process_handle = 0xFFFFFFFFU;

inline constexpr std::size_t max_wait_objects = 64U;

[[nodiscard]] constexpr bool NtSucceeded(std::uint32_t status) noexcept {
  return (status & 0x80000000U) == 0U;
}

// ============================================================================
// Kernel Object Types
// ============================================================================

enum class ObjectType : std::uint8_t {
  kUndefined = 0U,
  kThread = 1U,
  kMutant = 2U,
  kEvent = 3U,
  kSemaphore = 4U,
  kTimer = 5U,
  kFile = 6U,
  kModule = 7U,
  kNotifyListener = 8U,
  kEventQueue = 9U,
};

[[nodiscard]] constexpr std::string_view ToString(ObjectType type) noexcept {
  switch (type) {
    case ObjectType::kUndefined:
      return "Undefined";
    case ObjectType::kThread:
      return "Thread";
    case ObjectType::kMutant:
      return "Mutant";
    case ObjectType::kEvent:
      return "Event";
    case ObjectType::kSemaphore:
      return "Semaphore";
    case ObjectType::kTimer:
      return "Timer";
    case ObjectType::kFile:
      return "File";
    case ObjectType::kModule:
      return "Module";
    case ObjectType::kNotifyListener:
      return "NotifyListener";
    case ObjectType::kEventQueue:
      return "EventQueue";
  }
  return "Unknown";
}

enum class WaitAcquireResult : std::uint8_t {
  kNotSignaled = 0U,
  kAcquired = 1U,
  kAbandoned = 2U,
};

// ============================================================================
// WaitCoordinator: Deadlock-Free Multi-Object Wait Epoch Engine
// ============================================================================

// Shared synchronization hub owned by KernelState so KeWaitForSingleObject and
// KeWaitForMultipleObjects (WaitAny & WaitAll) evaluate and acquire any combination of
// waitable XObjects atomically under one mutex + condition variable without deadlocks or
// busy-spinning.
class WaitCoordinator {
 public:
  WaitCoordinator() = default;
  ~WaitCoordinator() = default;

  WaitCoordinator(const WaitCoordinator&) = delete;
  WaitCoordinator& operator=(const WaitCoordinator&) = delete;
  WaitCoordinator(WaitCoordinator&&) = delete;
  WaitCoordinator& operator=(WaitCoordinator&&) = delete;

  // Global fallback coordinator for standalone XObjects created with kernel_state == nullptr.
  [[nodiscard]] static WaitCoordinator& Fallback() noexcept;

  [[nodiscard]] std::mutex& mutex() noexcept { return mutex_; }
  [[nodiscard]] std::condition_variable& cv() noexcept { return cv_; }
  [[nodiscard]] std::uint64_t epoch_locked() const noexcept { return epoch_; }

  // Caller must hold mutex().
  void NotifyAllLocked() noexcept {
    ++epoch_;
    cv_.notify_all();
  }

  void NotifyAll() noexcept {
    {
      std::scoped_lock lock(mutex_);
      ++epoch_;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::uint64_t epoch_ = 0U;
};

// ============================================================================
// XObject Base Class & Intrusive Reference Handle
// ============================================================================

class XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kUndefined;

  XObject(KernelState* kernel_state, ObjectType type) noexcept;
  virtual ~XObject();

  XObject(const XObject&) = delete;
  XObject& operator=(const XObject&) = delete;
  XObject(XObject&&) = delete;
  XObject& operator=(XObject&&) = delete;

  // Intrusive reference counting.
  // Objects are constructed with pointer_ref_count == 1 (owned by creator).
  void Retain() noexcept;
  // Atomically retains a reference only if pointer_ref_count_ > 0 (safe for weak registries).
  [[nodiscard]] bool TryRetain() noexcept;
  void Release() noexcept;

  // Handle reference counting (each ObjectTable handle retains both a handle ref and a pointer
  // ref). When the last handle ref drops to 0, OnAllHandlesClosed() is invoked.
  void RetainHandle() noexcept;
  void ReleaseHandle() noexcept;

  // Guest NT pointer reference counting (ObReferenceObject*, ObLookupThreadByThreadId,
  // ObDereferenceObject). Each guest pointer ref retains an intrusive C++ ref; when
  // guest_pointer_ref_count_ transitions 1 -> 0, OnPointerReferencesZero() is invoked
  // (`[S7-KRN-02]`).
  void RetainPointerReference() noexcept;
  bool ReleasePointerReference() noexcept;
  void DrainGuestPointerReferencesForShutdown() noexcept;

  [[nodiscard]] std::int32_t ref_count() const noexcept {
    return pointer_ref_count_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::int32_t handle_ref_count() const noexcept {
    return handle_ref_count_.load(std::memory_order_seq_cst);
  }
  [[nodiscard]] std::int32_t pointer_ref_count() const noexcept {
    return guest_pointer_ref_count_.load(std::memory_order_seq_cst);
  }

  [[nodiscard]] ObjectType type() const noexcept { return type_; }
  [[nodiscard]] KernelState* kernel_state() const noexcept { return kernel_state_; }
  [[nodiscard]] WaitCoordinator& wait_coordinator() const noexcept;

  [[nodiscard]] std::string name() const;
  void set_name(std::string name);

  [[nodiscard]] std::uint32_t guest_object_ptr() const noexcept {
    return guest_object_ptr_.load(std::memory_order_acquire);
  }
  void set_guest_object_ptr(std::uint32_t guest_ptr) noexcept {
    guest_object_ptr_.store(guest_ptr, std::memory_order_release);
  }

  [[nodiscard]] std::uint32_t handle() const noexcept {
    return primary_handle_.load(std::memory_order_acquire);
  }
  void set_handle(std::uint32_t handle) noexcept {
    primary_handle_.store(handle, std::memory_order_release);
  }

  // Waitable interface.
  // timeout_ns == std::nullopt -> infinite wait; 0ULL -> non-blocking poll.
  // wait_mode: 0 = KernelMode (suppresses UserMode APCs even when alertable), 1 = UserMode.
  [[nodiscard]] std::uint32_t Wait(std::optional<std::uint64_t> timeout_ns = std::nullopt,
                                   bool alertable = false, std::uint8_t wait_mode = 1U);

  [[nodiscard]] static std::uint32_t WaitMultiple(
      std::span<XObject* const> objects, bool wait_all,
      std::optional<std::uint64_t> timeout_ns = std::nullopt, bool alertable = false,
      std::uint8_t wait_mode = 1U);

  // Atomically signals `signal_object` and waits on `wait_object` under a single
  // WaitCoordinator::mutex() hold so no pulse or state transition is lost between signal and wait.
  [[nodiscard]] static std::uint32_t SignalAndWait(
      XObject* signal_object, XObject* wait_object,
      std::optional<std::uint64_t> timeout_ns = std::nullopt, bool alertable = false,
      std::uint8_t wait_mode = 1U);

  [[nodiscard]] bool IsSignaled() const noexcept;
  [[nodiscard]] virtual bool IsWaitable() const noexcept { return true; }

  // Returns the calling thread's unique waiter ID: guest XThread::thread_id() when invoked on a
  // guest/host XThread, or a stable unique host-thread ID (>= 0xF0000001) on plain host threads.
  [[nodiscard]] static std::uint32_t CurrentWaiterThreadId() noexcept;

 protected:
  friend class WaitCoordinator;
  struct WaitRegistration;

  // Wait protocol hooks invoked while holding wait_coordinator().mutex().
  [[nodiscard]] virtual std::uint64_t PulseEpochLocked() const noexcept { return 0U; }
  virtual void OnWaitBeginLocked() noexcept {}
  virtual void OnWaitPulseMissedLocked(std::uint64_t /*wait_start_pulse_epoch*/) noexcept {}
  virtual void OnWaitEndLocked() noexcept {}
  [[nodiscard]] virtual std::uint32_t SignalForWaitLocked() noexcept {
    return x_status_object_type_mismatch;
  }

  [[nodiscard]] virtual bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                              std::uint64_t wait_start_pulse_epoch) const noexcept;
  [[nodiscard]] virtual WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept;

  // Invoked when handle_ref_count_ transitions 1 -> 0 (object still alive via pointer ref).
  virtual void OnAllHandlesClosed() {}
  // Invoked when guest_pointer_ref_count_ transitions 1 -> 0 (object still alive via C++ ref).
  virtual void OnPointerReferencesZero() {}

  KernelState* kernel_state_ = nullptr;
  ObjectType type_ = ObjectType::kUndefined;

 private:
  [[nodiscard]] static std::uint32_t WaitMultipleLocked(
      std::unique_lock<std::mutex>& lock, WaitCoordinator& coord, std::span<XObject* const> objects,
      bool wait_all, std::optional<std::uint64_t> timeout_ns, bool alertable,
      std::uint8_t wait_mode = 1U, WaitRegistration* pre_registered = nullptr);

  mutable std::mutex name_mutex_;
  std::string name_;
  std::atomic<std::int32_t> pointer_ref_count_{1};
  std::atomic<std::int32_t> handle_ref_count_{0};
  std::atomic<std::int32_t> guest_pointer_ref_count_{0};
  std::atomic<std::uint32_t> guest_object_ptr_{0U};
  std::atomic<std::uint32_t> primary_handle_{x_invalid_handle_value};
};

// ============================================================================
// Intrusive RAII Smart Pointer: ObjectRef<T>
// ============================================================================

template <typename T>
class ObjectRef {
 public:
  constexpr ObjectRef() noexcept = default;
  constexpr ObjectRef(std::nullptr_t) noexcept {}  // NOLINT(google-explicit-constructor)

  // Takes ownership of an existing pointer reference WITHOUT incrementing ref count.
  struct AdoptTag {};
  explicit ObjectRef(T* ptr, AdoptTag /*tag*/) noexcept : ptr_(ptr) {
    static_assert(std::is_base_of_v<XObject, T>, "ObjectRef<T> requires T derived from XObject");
  }

  // Retains a new pointer reference on `ptr`.
  explicit ObjectRef(T* ptr) noexcept : ptr_(ptr) {
    static_assert(std::is_base_of_v<XObject, T>, "ObjectRef<T> requires T derived from XObject");
    if (ptr_ != nullptr) {
      ptr_->Retain();
    }
  }

  ObjectRef(const ObjectRef& other) noexcept : ptr_(other.ptr_) {
    if (ptr_ != nullptr) {
      ptr_->Retain();
    }
  }

  template <typename U>
    requires std::is_convertible_v<U*, T*>
  ObjectRef(const ObjectRef<U>& other) noexcept : ptr_(other.Get()) {  // NOLINT
    if (ptr_ != nullptr) {
      ptr_->Retain();
    }
  }

  ObjectRef(ObjectRef&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}

  template <typename U>
    requires std::is_convertible_v<U*, T*>
  ObjectRef(ObjectRef<U>&& other) noexcept : ptr_(other.Release()) {}  // NOLINT

  ~ObjectRef() noexcept { Reset(); }

  ObjectRef& operator=(std::nullptr_t) noexcept {
    Reset();
    return *this;
  }

  ObjectRef& operator=(const ObjectRef& other) noexcept {
    if (this != &other) {
      T* next = other.ptr_;
      if (next != nullptr) {
        next->Retain();
      }
      Reset();
      ptr_ = next;
    }
    return *this;
  }

  ObjectRef& operator=(ObjectRef&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
    }
    return *this;
  }

  void Reset(T* next = nullptr) noexcept {
    static_assert(std::is_base_of_v<XObject, T>, "ObjectRef<T> requires T derived from XObject");
    T* old = std::exchange(ptr_, next);
    if (old != nullptr) {
      old->Release();
    }
  }

  [[nodiscard]] T* Release() noexcept { return std::exchange(ptr_, nullptr); }
  [[nodiscard]] T* Get() const noexcept { return ptr_; }
  [[nodiscard]] T* operator->() const noexcept { return ptr_; }
  [[nodiscard]] T& operator*() const noexcept { return *ptr_; }
  [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

  [[nodiscard]] friend bool operator==(const ObjectRef& lhs, const ObjectRef& rhs) noexcept {
    return lhs.ptr_ == rhs.ptr_;
  }
  [[nodiscard]] friend bool operator==(const ObjectRef& lhs, std::nullptr_t) noexcept {
    return lhs.ptr_ == nullptr;
  }

 private:
  T* ptr_ = nullptr;
};

template <typename T, typename... Args>
[[nodiscard]] ObjectRef<T> MakeObject(Args&&... args) {
  return ObjectRef<T>(new T(std::forward<Args>(args)...), typename ObjectRef<T>::AdoptTag{});
}

template <typename T>
[[nodiscard]] ObjectRef<T> RetainObject(T* ptr) noexcept {
  return ObjectRef<T>(ptr);
}

}  // namespace xello::kernel
