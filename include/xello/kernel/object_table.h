// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/kernel/xobject.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace xello::kernel {

// Thread-safe handle allocator & object registry for the Xbox 360 kernel HLE.
//
// Handle encoding (32-bit):
//   bit 31      : 1 (kernel handle sentinel 0x80000000)
//   bits [30:20]: 11-bit generation tag (0..2047; incremented on close to catch use-after-close!)
//   bits [19:2] : 18-bit slot index (1..262143; slot 0 reserved)
//   bits [1:0]  : 00 (stride 4)
// Initial sequential handles start at 0x80000004, 0x80000008, 0x8000000C, ...
class ObjectTable {
 public:
  static constexpr std::uint32_t handle_base = 0x80000000U;
  static constexpr std::uint32_t handle_stride = 4U;
  static constexpr std::uint32_t first_handle = 0x80000004U;
  static constexpr std::uint32_t slot_shift = 2U;
  static constexpr std::uint32_t slot_mask = 0x0003FFFFU;  // 18 bits
  static constexpr std::uint32_t generation_shift = 20U;
  static constexpr std::uint32_t generation_mask = 0x000007FFU;  // 11 bits
  static constexpr std::uint32_t max_slots = 0x0003FFFFU;

  ObjectTable();
  ~ObjectTable();

  ObjectTable(const ObjectTable&) = delete;
  ObjectTable& operator=(const ObjectTable&) = delete;
  ObjectTable(ObjectTable&&) = delete;
  ObjectTable& operator=(ObjectTable&&) = delete;

  // Allocates a fresh handle referencing `object` (calls object->RetainHandle()).
  [[nodiscard]] std::uint32_t AddHandle(XObject* object, std::uint32_t* out_handle);

  template <typename T>
  [[nodiscard]] std::uint32_t AddHandle(const ObjectRef<T>& object, std::uint32_t* out_handle) {
    return AddHandle(static_cast<XObject*>(object.Get()), out_handle);
  }

  // Allocates a new handle referencing the same underlying object as `src_handle`.
  [[nodiscard]] std::uint32_t DuplicateHandle(std::uint32_t src_handle,
                                              std::uint32_t* out_new_handle);

  // Increments or decrements the handle-table reference count of a specific handle slot.
  [[nodiscard]] std::uint32_t RetainHandle(std::uint32_t handle);
  [[nodiscard]] std::uint32_t ReleaseHandle(std::uint32_t handle);

  // Immediately closes `handle` (regardless of slot retain count), advances its slot generation
  // so stale copies are rejected, removes associated name mappings if no handles remain, and
  // releases the object outside the internal lock.
  [[nodiscard]] std::uint32_t RemoveHandle(std::uint32_t handle);

  // Looks up a live object by handle (validates handle bit pattern & generation tag).
  // Supports pseudo-handle x_current_thread_handle (0xFFFFFFFE).
  [[nodiscard]] ObjectRef<XObject> LookupObject(std::uint32_t handle) const;

  template <typename T>
  [[nodiscard]] ObjectRef<T> LookupObject(std::uint32_t handle) const {
    ObjectRef<XObject> base = LookupObject(handle);
    if (!base) {
      return {};
    }
    if constexpr (!std::is_same_v<T, XObject>) {
      if (base->type() != T::object_type) {
        return {};
      }
    }
    return ObjectRef<T>(static_cast<T*>(base.Release()), typename ObjectRef<T>::AdoptTag{});
  }

  // Case-insensitive named object registry (e.g., named events/mutants/semaphores/timers).
  [[nodiscard]] std::uint32_t AddNameMapping(std::string_view name, std::uint32_t handle);
  void RemoveNameMapping(std::string_view name);
  [[nodiscard]] std::uint32_t GetObjectByName(std::string_view name,
                                              std::uint32_t* out_handle) const;

  // Guest object pointer <-> XObject mapping (for KeInitializeEvent / KEVENT* / KTHREAD* etc.).
  void RegisterGuestObject(std::uint32_t guest_ptr, XObject* object);
  // Atomically inserts `object` at `guest_ptr` if absent, otherwise returns the existing object.
  [[nodiscard]] ObjectRef<XObject> RegisterGuestObjectIfAbsent(std::uint32_t guest_ptr,
                                                               XObject* object);
  void UnregisterGuestObject(std::uint32_t guest_ptr, const XObject* expected = nullptr);
  [[nodiscard]] ObjectRef<XObject> LookupByGuestPtr(std::uint32_t guest_ptr) const;

  // Atomically resolves `guest_ptr`, validates optional `expected_type`, and allocates a fresh
  // handle while holding `mutex_` throughout (`[S7-KRN-04]` ObOpenObjectByPointer).
  [[nodiscard]] std::uint32_t OpenHandleByGuestPtr(std::uint32_t guest_ptr,
                                                   std::optional<ObjectType> expected_type,
                                                   std::uint32_t* out_handle);

  template <typename T>
  [[nodiscard]] ObjectRef<T> LookupByGuestPtr(std::uint32_t guest_ptr) const {
    ObjectRef<XObject> base = LookupByGuestPtr(guest_ptr);
    if (!base) {
      return {};
    }
    if constexpr (!std::is_same_v<T, XObject>) {
      if (base->type() != T::object_type) {
        return {};
      }
    }
    return ObjectRef<T>(static_cast<T*>(base.Release()), typename ObjectRef<T>::AdoptTag{});
  }

  // Returns snapshots of all live distinct objects of type T currently in the table.
  template <typename T>
  [[nodiscard]] std::vector<ObjectRef<T>> GetObjectsByType() const {
    std::vector<ObjectRef<XObject>> raw = GetObjectsByTypeRaw(T::object_type);
    std::vector<ObjectRef<T>> out;
    out.reserve(raw.size());
    for (auto& obj : raw) {
      out.emplace_back(static_cast<T*>(obj.Release()), typename ObjectRef<T>::AdoptTag{});
    }
    return out;
  }

  // Releases every handle, name mapping, and guest-pointer mapping cleanly with zero leaks.
  void Reset();

  [[nodiscard]] std::size_t ActiveHandleCount() const noexcept;
  [[nodiscard]] std::size_t ActiveObjectCount() const;

  [[nodiscard]] static constexpr std::uint32_t EncodeHandle(std::uint32_t slot,
                                                            std::uint32_t generation) noexcept {
    return handle_base | ((generation & generation_mask) << generation_shift) |
           ((slot & slot_mask) << slot_shift);
  }

  [[nodiscard]] static constexpr bool DecodeHandle(std::uint32_t handle, std::uint32_t* out_slot,
                                                   std::uint32_t* out_generation) noexcept {
    if ((handle & handle_base) == 0U || (handle & (handle_stride - 1U)) != 0U) {
      return false;
    }
    const std::uint32_t slot = (handle >> slot_shift) & slot_mask;
    if (slot == 0U) {
      return false;
    }
    const std::uint32_t gen = (handle >> generation_shift) & generation_mask;
    if (out_slot != nullptr) {
      *out_slot = slot;
    }
    if (out_generation != nullptr) {
      *out_generation = gen;
    }
    return true;
  }

 private:
  struct HandleSlot {
    XObject* object = nullptr;
    std::uint32_t generation = 0U;
    std::uint32_t ref_count = 0U;
  };

  [[nodiscard]] static std::string NormalizeName(std::string_view name);
  [[nodiscard]] std::vector<ObjectRef<XObject>> GetObjectsByTypeRaw(ObjectType type) const;
  void PruneNameMappingsForHandleLocked(std::uint32_t handle);

  mutable std::mutex mutex_;
  std::vector<HandleSlot> slots_;  // index 0 unused sentinel
  std::vector<std::uint32_t> free_slots_;
  std::unordered_map<std::string, std::uint32_t> name_table_;
  std::unordered_map<std::uint32_t, XObject*> guest_ptr_table_;
  std::size_t active_handle_count_ = 0U;
};

}  // namespace xello::kernel
