// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/object_table.h"

#include "xello/kernel/xthread.h"

#include <cctype>
#include <cstdio>
#include <unordered_set>
#include <utility>

namespace xello::kernel {

ObjectTable::ObjectTable() {
  // Reserve slot 0 sentinel so allocated slot indices start at 1 (first handle = 0x80000004).
  slots_.emplace_back();
}

ObjectTable::~ObjectTable() {
  try {
    Reset();
  } catch (...) {
    std::fputs("ObjectTable::~ObjectTable caught unexpected exception during Reset()\n", stderr);
  }
}

std::string ObjectTable::NormalizeName(std::string_view name) {
  std::string out;
  out.reserve(name.size());
  for (const unsigned char ch : name) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  return out;
}

std::uint32_t ObjectTable::AddHandle(XObject* object, std::uint32_t* out_handle) {
  if (object == nullptr || out_handle == nullptr) {
    return x_status_invalid_parameter;
  }

  std::uint32_t handle = x_invalid_handle_value;
  {
    std::scoped_lock lock(mutex_);
    std::uint32_t slot_index = 0U;
    if (!free_slots_.empty()) {
      slot_index = free_slots_.back();
      free_slots_.pop_back();
    } else {
      if (slots_.size() > max_slots) {
        return x_status_no_memory;
      }
      slot_index = static_cast<std::uint32_t>(slots_.size());
      slots_.emplace_back();
    }

    HandleSlot& slot = slots_[slot_index];
    slot.object = object;
    slot.ref_count = 1U;
    handle = EncodeHandle(slot_index, slot.generation);
    ++active_handle_count_;
    object->RetainHandle();
    if (object->handle() == x_invalid_handle_value) {
      object->set_handle(handle);
    }
  }

  *out_handle = handle;
  return x_status_success;
}

std::uint32_t ObjectTable::DuplicateHandle(std::uint32_t src_handle,
                                           std::uint32_t* out_new_handle) {
  if (out_new_handle == nullptr) {
    return x_status_invalid_parameter;
  }
  ObjectRef<XObject> obj = LookupObject(src_handle);
  if (!obj) {
    return x_status_invalid_handle;
  }
  return AddHandle(obj.Get(), out_new_handle);
}

std::uint32_t ObjectTable::RetainHandle(std::uint32_t handle) {
  std::uint32_t slot_index = 0U;
  std::uint32_t gen = 0U;
  if (!DecodeHandle(handle, &slot_index, &gen)) {
    return x_status_invalid_handle;
  }

  std::scoped_lock lock(mutex_);
  if (slot_index >= slots_.size()) {
    return x_status_invalid_handle;
  }
  HandleSlot& slot = slots_[slot_index];
  if (slot.object == nullptr || slot.generation != gen) {
    return x_status_invalid_handle;
  }
  ++slot.ref_count;
  return x_status_success;
}

std::uint32_t ObjectTable::ReleaseHandle(std::uint32_t handle) {
  std::uint32_t slot_index = 0U;
  std::uint32_t gen = 0U;
  if (!DecodeHandle(handle, &slot_index, &gen)) {
    return x_status_invalid_handle;
  }

  XObject* to_release = nullptr;
  {
    std::scoped_lock lock(mutex_);
    if (slot_index >= slots_.size()) {
      return x_status_invalid_handle;
    }
    HandleSlot& slot = slots_[slot_index];
    if (slot.object == nullptr || slot.generation != gen) {
      return x_status_invalid_handle;
    }
    if (slot.ref_count > 1U) {
      --slot.ref_count;
      return x_status_success;
    }
    to_release = slot.object;
    slot.object = nullptr;
    slot.ref_count = 0U;
    slot.generation = (slot.generation + 1U) & generation_mask;
    free_slots_.push_back(slot_index);
    if (active_handle_count_ > 0U) {
      --active_handle_count_;
    }
    PruneNameMappingsForHandleLocked(handle);
    if (to_release->handle() == handle) {
      to_release->set_handle(x_invalid_handle_value);
    }
  }

  if (to_release != nullptr) {
    to_release->ReleaseHandle();
  }
  return x_status_success;
}

std::uint32_t ObjectTable::RemoveHandle(std::uint32_t handle) {
  std::uint32_t slot_index = 0U;
  std::uint32_t gen = 0U;
  if (!DecodeHandle(handle, &slot_index, &gen)) {
    return x_status_invalid_handle;
  }

  XObject* to_release = nullptr;
  {
    std::scoped_lock lock(mutex_);
    if (slot_index >= slots_.size()) {
      return x_status_invalid_handle;
    }
    HandleSlot& slot = slots_[slot_index];
    if (slot.object == nullptr || slot.generation != gen) {
      return x_status_invalid_handle;
    }
    to_release = slot.object;
    slot.object = nullptr;
    slot.ref_count = 0U;
    slot.generation = (slot.generation + 1U) & generation_mask;
    free_slots_.push_back(slot_index);
    if (active_handle_count_ > 0U) {
      --active_handle_count_;
    }
    PruneNameMappingsForHandleLocked(handle);
    if (to_release->handle() == handle) {
      to_release->set_handle(x_invalid_handle_value);
    }
  }

  if (to_release != nullptr) {
    to_release->ReleaseHandle();
  }
  return x_status_success;
}

ObjectRef<XObject> ObjectTable::LookupObject(std::uint32_t handle) const {
  if (handle == x_current_thread_handle) {
    if (XThread* current = XThread::GetCurrentThread(); current != nullptr) {
      return ObjectRef<XObject>(current);
    }
    return {};
  }

  std::uint32_t slot_index = 0U;
  std::uint32_t gen = 0U;
  if (!DecodeHandle(handle, &slot_index, &gen)) {
    return {};
  }

  std::scoped_lock lock(mutex_);
  if (slot_index >= slots_.size()) {
    return {};
  }
  const HandleSlot& slot = slots_[slot_index];
  if (slot.object == nullptr || slot.generation != gen) {
    return {};
  }
  return ObjectRef<XObject>(slot.object);
}

std::uint32_t ObjectTable::AddNameMapping(std::string_view name, std::uint32_t handle) {
  if (name.empty()) {
    return x_status_invalid_parameter;
  }
  std::uint32_t slot_index = 0U;
  std::uint32_t gen = 0U;
  if (!DecodeHandle(handle, &slot_index, &gen)) {
    return x_status_invalid_handle;
  }

  const std::string key = NormalizeName(name);
  std::scoped_lock lock(mutex_);
  if (slot_index >= slots_.size() || slots_[slot_index].object == nullptr ||
      slots_[slot_index].generation != gen) {
    return x_status_invalid_handle;
  }

  if (const auto it = name_table_.find(key); it != name_table_.end()) {
    std::uint32_t ex_slot = 0U;
    std::uint32_t ex_gen = 0U;
    if (DecodeHandle(it->second, &ex_slot, &ex_gen) && ex_slot < slots_.size() &&
        slots_[ex_slot].object != nullptr && slots_[ex_slot].generation == ex_gen) {
      return x_status_object_name_collision;
    }
    name_table_.erase(it);
  }

  name_table_.emplace(key, handle);
  slots_[slot_index].object->set_name(std::string(name));
  return x_status_success;
}

void ObjectTable::RemoveNameMapping(std::string_view name) {
  if (name.empty()) {
    return;
  }
  const std::string key = NormalizeName(name);
  std::scoped_lock lock(mutex_);
  name_table_.erase(key);
}

std::uint32_t ObjectTable::GetObjectByName(std::string_view name, std::uint32_t* out_handle) const {
  if (name.empty() || out_handle == nullptr) {
    return x_status_invalid_parameter;
  }
  const std::string key = NormalizeName(name);
  std::scoped_lock lock(mutex_);
  const auto it = name_table_.find(key);
  if (it == name_table_.end()) {
    *out_handle = x_invalid_handle_value;
    return x_status_object_name_not_found;
  }
  std::uint32_t slot_index = 0U;
  std::uint32_t gen = 0U;
  if (!DecodeHandle(it->second, &slot_index, &gen) || slot_index >= slots_.size() ||
      slots_[slot_index].object == nullptr || slots_[slot_index].generation != gen) {
    *out_handle = x_invalid_handle_value;
    return x_status_object_name_not_found;
  }
  *out_handle = it->second;
  return x_status_success;
}

void ObjectTable::RegisterGuestObject(std::uint32_t guest_ptr, XObject* object) {
  if (guest_ptr == 0U || object == nullptr) {
    return;
  }
  XObject* prev = nullptr;
  {
    std::scoped_lock lock(mutex_);
    if (const auto it = guest_ptr_table_.find(guest_ptr); it != guest_ptr_table_.end()) {
      if (it->second == object) {
        return;
      }
      prev = it->second;
      it->second = object;
    } else {
      guest_ptr_table_.emplace(guest_ptr, object);
    }
    object->Retain();
    object->set_guest_object_ptr(guest_ptr);
  }
  if (prev != nullptr) {
    prev->Release();
  }
}

ObjectRef<XObject> ObjectTable::RegisterGuestObjectIfAbsent(std::uint32_t guest_ptr,
                                                            XObject* object) {
  if (guest_ptr == 0U || object == nullptr) {
    return {};
  }
  std::scoped_lock lock(mutex_);
  if (const auto it = guest_ptr_table_.find(guest_ptr);
      it != guest_ptr_table_.end() && it->second != nullptr) {
    return ObjectRef<XObject>(it->second);
  }
  guest_ptr_table_.emplace(guest_ptr, object);
  object->Retain();
  object->set_guest_object_ptr(guest_ptr);
  return ObjectRef<XObject>(object);
}

void ObjectTable::UnregisterGuestObject(std::uint32_t guest_ptr, const XObject* expected) {
  if (guest_ptr == 0U) {
    return;
  }
  XObject* removed = nullptr;
  {
    std::scoped_lock lock(mutex_);
    const auto it = guest_ptr_table_.find(guest_ptr);
    if (it == guest_ptr_table_.end()) {
      return;
    }
    if (expected != nullptr && it->second != expected) {
      return;
    }
    removed = it->second;
    guest_ptr_table_.erase(it);
  }
  if (removed != nullptr) {
    removed->Release();
  }
}

ObjectRef<XObject> ObjectTable::LookupByGuestPtr(std::uint32_t guest_ptr) const {
  if (guest_ptr == 0U) {
    return {};
  }
  std::scoped_lock lock(mutex_);
  const auto it = guest_ptr_table_.find(guest_ptr);
  if (it == guest_ptr_table_.end() || it->second == nullptr) {
    return {};
  }
  return ObjectRef<XObject>(it->second);
}

std::uint32_t ObjectTable::OpenHandleByGuestPtr(std::uint32_t guest_ptr,
                                                std::optional<ObjectType> expected_type,
                                                std::uint32_t* out_handle) {
  if (guest_ptr == 0U || out_handle == nullptr) {
    return x_status_invalid_parameter;
  }

  std::uint32_t handle = x_invalid_handle_value;
  {
    std::scoped_lock lock(mutex_);
    const auto it = guest_ptr_table_.find(guest_ptr);
    if (it == guest_ptr_table_.end() || it->second == nullptr) {
      return x_status_invalid_parameter;
    }
    XObject* object = it->second;
    if (expected_type.has_value() && object->type() != *expected_type) {
      return x_status_object_type_mismatch;
    }

    std::uint32_t slot_index = 0U;
    if (!free_slots_.empty()) {
      slot_index = free_slots_.back();
      free_slots_.pop_back();
    } else {
      if (slots_.size() > max_slots) {
        return x_status_no_memory;
      }
      slot_index = static_cast<std::uint32_t>(slots_.size());
      slots_.emplace_back();
    }

    HandleSlot& slot = slots_[slot_index];
    slot.object = object;
    slot.ref_count = 1U;
    handle = EncodeHandle(slot_index, slot.generation);
    ++active_handle_count_;
    object->RetainHandle();
    if (object->handle() == x_invalid_handle_value) {
      object->set_handle(handle);
    }
  }

  *out_handle = handle;
  return x_status_success;
}

std::vector<ObjectRef<XObject>> ObjectTable::GetObjectsByTypeRaw(ObjectType type) const {
  std::vector<ObjectRef<XObject>> result;
  std::unordered_set<const XObject*> seen;
  std::scoped_lock lock(mutex_);
  for (std::size_t i = 1U; i < slots_.size(); ++i) {
    XObject* obj = slots_[i].object;
    if (obj != nullptr && obj->type() == type && seen.insert(obj).second) {
      result.emplace_back(obj);
    }
  }
  // Guest-pointer-only objects (e.g. KeInitializeMutant / KeInitializeEvent with no handle) must
  // be visible too, otherwise AbandonMutantsOwnedBy() never abandons inline KMUTANTs.
  for (const auto& [guest_ptr, obj] : guest_ptr_table_) {
    (void)guest_ptr;
    if (obj != nullptr && obj->type() == type && seen.insert(obj).second) {
      result.emplace_back(obj);
    }
  }
  return result;
}

void ObjectTable::Reset() {
  std::vector<XObject*> handle_releases;
  std::vector<XObject*> guest_releases;

  {
    std::scoped_lock lock(mutex_);
    handle_releases.reserve(active_handle_count_);
    for (std::size_t i = 1U; i < slots_.size(); ++i) {
      HandleSlot& slot = slots_[i];
      if (slot.object != nullptr) {
        handle_releases.push_back(slot.object);
        slot.object->set_handle(x_invalid_handle_value);
        slot.object = nullptr;
        slot.ref_count = 0U;
        slot.generation = (slot.generation + 1U) & generation_mask;
      }
    }
    slots_.clear();
    slots_.emplace_back();  // Restore slot 0 sentinel
    free_slots_.clear();
    name_table_.clear();
    active_handle_count_ = 0U;

    guest_releases.reserve(guest_ptr_table_.size());
    for (const auto& [ptr, obj] : guest_ptr_table_) {
      (void)ptr;
      if (obj != nullptr) {
        guest_releases.push_back(obj);
      }
    }
    guest_ptr_table_.clear();
  }

  // Drain any guest-leaked ObReferenceObject* pointer references on BOTH handle-only and
  // guest-pointer-registered objects BEFORE dropping our table references so neither leaks host
  // XObjects nor triggers use-after-free when an object appears in both lists.
  for (XObject* obj : handle_releases) {
    obj->DrainGuestPointerReferencesForShutdown();
  }
  for (XObject* obj : guest_releases) {
    obj->DrainGuestPointerReferencesForShutdown();
  }
  for (XObject* obj : handle_releases) {
    obj->ReleaseHandle();
  }
  for (XObject* obj : guest_releases) {
    obj->Release();
  }
}

std::size_t ObjectTable::ActiveHandleCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return active_handle_count_;
}

std::size_t ObjectTable::ActiveObjectCount() const {
  std::unordered_set<const XObject*> distinct;
  std::scoped_lock lock(mutex_);
  for (std::size_t i = 1U; i < slots_.size(); ++i) {
    if (slots_[i].object != nullptr) {
      distinct.insert(slots_[i].object);
    }
  }
  for (const auto& [ptr, obj] : guest_ptr_table_) {
    (void)ptr;
    if (obj != nullptr) {
      distinct.insert(obj);
    }
  }
  return distinct.size();
}

void ObjectTable::PruneNameMappingsForHandleLocked(std::uint32_t handle) {
  for (auto it = name_table_.begin(); it != name_table_.end();) {
    if (it->second == handle) {
      it = name_table_.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace xello::kernel
