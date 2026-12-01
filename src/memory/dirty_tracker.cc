// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/dirty_tracker.h"

#include <algorithm>
#include <arm_acle.h>
#include <cstring>

namespace xello::memory {

namespace {

[[nodiscard]] inline std::uint64_t LoadUnalignedU64(const std::uint8_t* ptr) noexcept {
  std::uint64_t value = 0U;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

[[nodiscard]] inline std::uint32_t LoadUnalignedU32(const std::uint8_t* ptr) noexcept {
  std::uint32_t value = 0U;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

[[nodiscard]] inline std::uint16_t LoadUnalignedU16(const std::uint8_t* ptr) noexcept {
  std::uint16_t value = 0U;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

}  // namespace

ShadowPageTable::ShadowPageTable()
    : entries_(std::make_unique<std::atomic<std::uint32_t>[]>(virtual_page_count_4k)) {}

void ShadowPageTable::Clear() noexcept {
  if (!entries_) {
    return;
  }
  for (std::uint32_t i = 0U; i < virtual_page_count_4k; ++i) {
    entries_[i].store(0U, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

ShadowPageEntry ShadowPageTable::Load(std::uint32_t page_index) const noexcept {
  if (!entries_ || page_index >= virtual_page_count_4k) {
    return ShadowPageEntry{};
  }
  return ShadowPageEntry{entries_[page_index].load(std::memory_order_acquire)};
}

ShadowPageEntry ShadowPageTable::LoadAddress(std::uint32_t guest_address) const noexcept {
  return Load(guest_address >> guest_page_shift_4k);
}

void ShadowPageTable::Store(std::uint32_t page_index, ShadowPageEntry entry) noexcept {
  if (!entries_ || page_index >= virtual_page_count_4k) {
    return;
  }
  entries_[page_index].store(entry.raw, std::memory_order_release);
}

void ShadowPageTable::StoreAddress(std::uint32_t guest_address, ShadowPageEntry entry) noexcept {
  Store(guest_address >> guest_page_shift_4k, entry);
}

void ShadowPageTable::SetRange(std::uint32_t first_page, std::uint32_t page_count,
                               ShadowPageEntry entry) noexcept {
  if (!entries_ || first_page >= virtual_page_count_4k || page_count == 0U) {
    return;
  }
  const std::uint32_t max_count = virtual_page_count_4k - first_page;
  const std::uint32_t clamped = std::min(page_count, max_count);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    entries_[first_page + i].store(entry.raw, std::memory_order_release);
  }
}

PageAccess ShadowPageTable::ComputeHostPage16KUnion(std::uint32_t guest_address) const noexcept {
  if (!entries_) {
    return PageAccess::kNoAccess;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  PageAccess combined = PageAccess::kNoAccess;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const ShadowPageEntry entry = Load(base_sub_page + i);
    if (entry.IsAllocated() && !entry.IsGuard()) {
      // Only R/W contribute to host OS protections; X is purely logical in ShadowPageEntry.
      if (entry.IsReadable()) {
        combined = CombinePageAccess(combined, PageAccess::kReadOnly);
      }
      if (entry.IsWritable()) {
        combined = CombinePageAccess(combined, PageAccess::kWriteOnly);
      }
    }
  }
  return combined;
}

bool ShadowPageTable::HasMixedSubPageState(std::uint32_t guest_address) const noexcept {
  if (!entries_) {
    return false;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  const ShadowPageEntry first = Load(base_sub_page);
  for (std::uint32_t i = 1U; i < 4U; ++i) {
    const ShadowPageEntry current = Load(base_sub_page + i);
    if (current.Access() != first.Access() || current.IsAllocated() != first.IsAllocated() ||
        current.IsGuard() != first.IsGuard() ||
        current.HasTranslatedCode() != first.HasTranslatedCode()) {
      return true;
    }
  }
  return false;
}

void ShadowPageTable::UpdateHostPage16KMixedFlags(std::uint32_t guest_address) noexcept {
  if (!entries_) {
    return;
  }
  const std::uint32_t base_sub_page = (guest_address >> guest_page_shift_4k) & ~3U;
  const bool mixed = HasMixedSubPageState(guest_address);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    (void)UpdateEntry(base_sub_page + i,
                      [mixed](ShadowPageEntry& entry) noexcept { entry.SetMixedHostPage(mixed); });
  }
}

void ShadowPageTable::MarkTranslatedCode(std::uint32_t guest_address, std::uint32_t size,
                                         std::uint32_t code_hash_24) noexcept {
  if (!entries_ || size == 0U) {
    return;
  }
  const std::uint64_t start = guest_address;
  const std::uint64_t end = std::min<std::uint64_t>(start + size, virtual_address_space_size);
  const auto first_page = static_cast<std::uint32_t>(start >> guest_page_shift_4k);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> guest_page_shift_4k);

  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    (void)UpdateEntry(page, [code_hash_24](ShadowPageEntry& entry) noexcept {
      entry.SetHasTranslatedCode(true);
      entry.SetCodeDirty(false);
      if (code_hash_24 != 0U) {
        entry.SetCodeHash24(code_hash_24);
      }
    });
  }

  const std::uint32_t first_host_page = first_page & ~3U;
  const std::uint32_t last_host_page = last_page & ~3U;
  for (std::uint32_t host_page = first_host_page; host_page <= last_host_page; host_page += 4U) {
    UpdateHostPage16KMixedFlags(host_page << guest_page_shift_4k);
  }
}

void ShadowPageTable::ClearTranslatedCode(std::uint32_t guest_address,
                                          std::uint32_t size) noexcept {
  if (!entries_ || size == 0U) {
    return;
  }
  const std::uint64_t start = guest_address;
  const std::uint64_t end = std::min<std::uint64_t>(start + size, virtual_address_space_size);
  const auto first_page = static_cast<std::uint32_t>(start >> guest_page_shift_4k);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> guest_page_shift_4k);

  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    (void)UpdateEntry(page, [](ShadowPageEntry& entry) noexcept {
      entry.SetHasTranslatedCode(false);
      entry.SetCodeDirty(false);
      entry.SetCodeHash24(0U);
    });
  }

  const std::uint32_t first_host_page = first_page & ~3U;
  const std::uint32_t last_host_page = last_page & ~3U;
  for (std::uint32_t host_page = first_host_page; host_page <= last_host_page; host_page += 4U) {
    UpdateHostPage16KMixedFlags(host_page << guest_page_shift_4k);
  }
}

DirtyTracker::DirtyTracker() noexcept {
  ResetAllClean();
}

void DirtyTracker::ResetAllClean() noexcept {
  for (auto& entry : dirty_pages_) {
    entry.store(clean_state, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void DirtyTracker::MarkAllDirty() noexcept {
  for (auto& entry : dirty_pages_) {
    entry.store(dirty_state, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

void DirtyTracker::MarkRangeDirty(std::uint32_t phys_addr, std::uint32_t length) noexcept {
  if (length == 0U) {
    return;
  }
  const auto start = static_cast<std::uint64_t>(phys_addr & physical_address_mask);
  const std::uint64_t end = std::min<std::uint64_t>(start + length, physical_ram_size);
  if (start >= end) {
    return;
  }
  const auto first_page = static_cast<std::uint32_t>(start >> page_shift);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> page_shift);

  std::atomic_thread_fence(std::memory_order_release);
  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    dirty_pages_[page].store(dirty_state, std::memory_order_relaxed);
  }
  std::atomic_thread_fence(std::memory_order_release);
}

bool DirtyTracker::HasDirtyPagesInRange(std::uint32_t phys_addr, std::uint32_t length,
                                        DirtyConsumer consumer) const noexcept {
  if (length == 0U) {
    return false;
  }
  const auto start = static_cast<std::uint64_t>(phys_addr & physical_address_mask);
  const std::uint64_t end = std::min<std::uint64_t>(start + length, physical_ram_size);
  if (start >= end) {
    return false;
  }
  const auto first_page = static_cast<std::uint32_t>(start >> page_shift);
  const auto last_page = static_cast<std::uint32_t>((end - 1ULL) >> page_shift);
  const std::uint8_t bit = DirtyConsumerBit(consumer);

  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    if ((dirty_pages_[page].load(std::memory_order_acquire) & bit) == 0U) {
      return true;
    }
  }
  return false;
}

std::uint32_t DirtyTracker::HashBytes(const void* data, std::size_t length,
                                      std::uint32_t seed) noexcept {
  if (data == nullptr || length == 0U) {
    return seed;
  }

  const auto* ptr = static_cast<const std::uint8_t*>(data);
  std::uint32_t crc = ~seed;

  // Unrolled 64-byte hardware FEAT_CRC32 loop (8 x 8-byte __crc32cd per iteration).
  while (length >= 64U) {
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 0U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 8U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 16U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 24U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 32U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 40U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 48U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + 56U));
    ptr += 64U;
    length -= 64U;
  }

  while (length >= 8U) {
    crc = __crc32cd(crc, LoadUnalignedU64(ptr));
    ptr += 8U;
    length -= 8U;
  }

  if (length >= 4U) {
    crc = __crc32cw(crc, LoadUnalignedU32(ptr));
    ptr += 4U;
    length -= 4U;
  }

  if (length >= 2U) {
    crc = __crc32ch(crc, LoadUnalignedU16(ptr));
    ptr += 2U;
    length -= 2U;
  }

  if (length >= 1U) {
    crc = __crc32cb(crc, *ptr);
  }

  return ~crc;
}

std::uint32_t DirtyTracker::HashPage4K(const void* page_data, std::uint32_t seed) noexcept {
  if (page_data == nullptr) {
    return seed;
  }

  const auto* ptr = static_cast<const std::uint8_t*>(page_data);
  std::uint32_t crc = ~seed;

  // 4,096 bytes = 64 iterations of 64 bytes (half an Apple Silicon 128 B cache line per step).
  for (std::size_t offset = 0U; offset < page_size; offset += 64U) {
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 0U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 8U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 16U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 24U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 32U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 40U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 48U));
    crc = __crc32cd(crc, LoadUnalignedU64(ptr + offset + 56U));
  }

  return ~crc;
}

}  // namespace xello::memory
