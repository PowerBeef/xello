// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/guest_allocator.h"

#include "xello/memory/memory.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iterator>
#include <spdlog/spdlog.h>
#include <vector>

namespace xello::memory {

namespace {

inline constexpr std::size_t min_granule = 16U;
inline constexpr std::size_t min_pool_bytes = 64U;
inline constexpr std::uint64_t max_guest_alignment = 0x80000000ULL;  // 2 GiB

[[nodiscard]] constexpr std::uint64_t AlignUp64(std::uint64_t value,
                                                std::uint64_t alignment) noexcept {
  const std::uint64_t mask = alignment - 1ULL;
  return (value + mask) & ~mask;
}

}  // namespace

GuestAllocator::~GuestAllocator() {
  Shutdown();
}

void GuestAllocator::InsertFreeIntervalLocked(std::uint64_t addr, std::uint64_t size) {
  if (size == 0ULL) {
    return;
  }
  free_by_addr_.emplace(addr, size);
  free_by_size_.emplace(size, addr);
}

void GuestAllocator::RemoveFreeIntervalLocked(
    std::map<std::uint64_t, std::uint64_t>::iterator addr_it) {
  const std::uint64_t addr = addr_it->first;
  const std::uint64_t size = addr_it->second;
  free_by_size_.erase(std::pair<std::uint64_t, std::uint64_t>{size, addr});
  free_by_addr_.erase(addr_it);
}

bool GuestAllocator::Initialize(std::uint32_t guest_base, void* host_base, std::size_t pool_size) {
  std::scoped_lock lock(mutex_);
  initialized_ = false;
  memory_ = nullptr;
  host_base_ = nullptr;
  guest_base_ = 0U;
  pool_size_ = 0U;
  used_bytes_ = 0U;
  peak_bytes_ = 0U;
  allocation_count_ = 0U;
  free_by_addr_.clear();
  free_by_size_.clear();
  allocations_.clear();

  if (host_base == nullptr || pool_size < min_pool_bytes ||
      pool_size > virtual_address_space_size) {
    return false;
  }
  if (static_cast<std::uint64_t>(guest_base) + static_cast<std::uint64_t>(pool_size) >
      virtual_address_space_size) {
    return false;
  }

  // Align the pool start up to min_granule if caller passed an unaligned host pointer, and
  // ensure guest_base_ is strictly non-zero so Allocate() can never return 0 for a valid block.
  auto* raw_host_ptr = static_cast<std::uint8_t*>(host_base);
  const auto raw_host = reinterpret_cast<std::uintptr_t>(raw_host_ptr);
  const std::uintptr_t aligned_host = (raw_host + (min_granule - 1U)) & ~(min_granule - 1U);
  auto lead_pad = static_cast<std::size_t>(aligned_host - raw_host);
  if (guest_base == 0U && lead_pad == 0U) {
    lead_pad = min_granule;
  }
  if (lead_pad >= pool_size || (pool_size - lead_pad) < min_pool_bytes) {
    return false;
  }

  const std::size_t usable_pool_size = (pool_size - lead_pad) & ~(min_granule - 1U);
  if (usable_pool_size < min_pool_bytes) {
    return false;
  }

  const std::uint64_t usable_guest_base =
      static_cast<std::uint64_t>(guest_base) + static_cast<std::uint64_t>(lead_pad);
  if (usable_guest_base + static_cast<std::uint64_t>(usable_pool_size) >
      virtual_address_space_size) {
    return false;
  }

  host_base_ = raw_host_ptr + lead_pad;
  guest_base_ = static_cast<std::uint32_t>(usable_guest_base);
  pool_size_ = usable_pool_size;
  initialized_ = true;

  InsertFreeIntervalLocked(usable_guest_base, static_cast<std::uint64_t>(usable_pool_size));
  return true;
}

bool GuestAllocator::Initialize(Memory& memory, std::uint32_t guest_base, std::uint32_t pool_size) {
  if (!memory.IsInitialized() || pool_size == 0U) {
    return false;
  }
  if (static_cast<std::uint64_t>(guest_base) + static_cast<std::uint64_t>(pool_size) >
      virtual_address_space_size) {
    return false;
  }
  void* host_ptr = memory.TranslateVirtual(guest_base);
  if (!Initialize(guest_base, host_ptr, pool_size)) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  memory_ = &memory;
  return true;
}

void GuestAllocator::Shutdown() {
  std::scoped_lock lock(mutex_);
  initialized_ = false;
  memory_ = nullptr;
  host_base_ = nullptr;
  guest_base_ = 0U;
  pool_size_ = 0U;
  used_bytes_ = 0U;
  peak_bytes_ = 0U;
  allocation_count_ = 0U;
  free_by_addr_.clear();
  free_by_size_.clear();
  allocations_.clear();
}

bool GuestAllocator::IsInitialized() const noexcept {
  std::scoped_lock lock(mutex_);
  return initialized_;
}

std::uint32_t GuestAllocator::Allocate(std::size_t size, std::size_t alignment) {
  if (size == 0U) {
    return 0U;
  }

  const std::size_t effective_align =
      (alignment == 0U) ? min_granule : std::max(alignment, min_granule);
  if (!std::has_single_bit(effective_align) ||
      static_cast<std::uint64_t>(effective_align) > max_guest_alignment) {
    return 0U;
  }

  std::scoped_lock lock(mutex_);
  if (!initialized_ || size > pool_size_) {
    return 0U;
  }

  const std::uint64_t alloc_size = AlignUp64(static_cast<std::uint64_t>(size), min_granule);
  if (alloc_size == 0ULL || alloc_size > static_cast<std::uint64_t>(pool_size_)) {
    return 0U;
  }

  const auto align_u64 = static_cast<std::uint64_t>(effective_align);
  auto size_it = free_by_size_.lower_bound(std::pair<std::uint64_t, std::uint64_t>{alloc_size, 0U});
  std::uint64_t chosen_blk_addr = 0ULL;
  std::uint64_t chosen_blk_size = 0ULL;
  std::uint64_t aligned_addr = 0ULL;
  bool found = false;

  for (; size_it != free_by_size_.end(); ++size_it) {
    const std::uint64_t blk_size = size_it->first;
    const std::uint64_t blk_addr = size_it->second;
    const std::uint64_t blk_end = blk_addr + blk_size;
    const std::uint64_t candidate = AlignUp64(blk_addr, align_u64);
    if (candidate >= blk_addr && candidate <= blk_end && (blk_end - candidate) >= alloc_size &&
        candidate != 0ULL && candidate < virtual_address_space_size) {
      chosen_blk_addr = blk_addr;
      chosen_blk_size = blk_size;
      aligned_addr = candidate;
      found = true;
      break;
    }
  }

  if (!found) {
    return 0U;
  }

  // Remove the selected free interval and return any unallocated leading/trailing slices to the
  // free sets — zero wasted alignment padding for 64 KiB or arbitrary power-of-2 alignments.
  const auto addr_it = free_by_addr_.find(chosen_blk_addr);
  if (addr_it == free_by_addr_.end()) {
    return 0U;
  }
  RemoveFreeIntervalLocked(addr_it);

  const std::uint64_t prefix_size = aligned_addr - chosen_blk_addr;
  const std::uint64_t alloc_end = aligned_addr + alloc_size;
  const std::uint64_t blk_end = chosen_blk_addr + chosen_blk_size;
  const std::uint64_t suffix_size = blk_end - alloc_end;

  if (prefix_size > 0ULL) {
    InsertFreeIntervalLocked(chosen_blk_addr, prefix_size);
  }
  if (suffix_size > 0ULL) {
    InsertFreeIntervalLocked(alloc_end, suffix_size);
  }

  const auto guest_addr = static_cast<std::uint32_t>(aligned_addr);
  allocations_.emplace(guest_addr, alloc_size);

  used_bytes_ += static_cast<std::size_t>(alloc_size);
  peak_bytes_ = std::max(peak_bytes_, used_bytes_);
  ++allocation_count_;

  if (memory_ != nullptr && Memory::IsPhysicalMirrorAddress(guest_addr)) {
    std::uint32_t phys = Memory::PhysicalMirrorToPhysical(guest_addr);
    std::uint64_t remaining = alloc_size;
    while (remaining > 0ULL) {
      const std::uint64_t chunk = std::min<std::uint64_t>(remaining, physical_ram_size - phys);
      memory_->dirty_tracker().MarkRangeDirty(phys, static_cast<std::uint32_t>(chunk));
      remaining -= chunk;
      phys = 0U;
    }
  }

  return guest_addr;
}

bool GuestAllocator::Free(std::uint32_t guest_addr) {
  if (guest_addr == 0U) {
    return false;
  }

  std::scoped_lock lock(mutex_);
  if (!initialized_) {
    return false;
  }

  const auto alloc_it = allocations_.find(guest_addr);
  if (alloc_it == allocations_.end()) {
    spdlog::warn(
        "xello-memory: GuestAllocator::Free rejected invalid/unallocated/double-freed address "
        "0x{:08X} (pool=[0x{:08X}, 0x{:08X}))",
        guest_addr, guest_base_,
        static_cast<std::uint32_t>(static_cast<std::uint64_t>(guest_base_) + pool_size_));
    return false;
  }

  auto freed_addr = static_cast<std::uint64_t>(guest_addr);
  std::uint64_t freed_size = alloc_it->second;
  allocations_.erase(alloc_it);

  if (used_bytes_ >= static_cast<std::size_t>(freed_size)) {
    used_bytes_ -= static_cast<std::size_t>(freed_size);
  } else {
    used_bytes_ = 0U;
  }
  if (allocation_count_ > 0U) {
    --allocation_count_;
  }

  // Coalesce immediately with adjacent left and right free intervals in host metadata.
  auto next_it = free_by_addr_.lower_bound(freed_addr);
  if (next_it != free_by_addr_.begin()) {
    auto prev_it = std::prev(next_it);
    if (prev_it->first + prev_it->second == freed_addr) {
      freed_addr = prev_it->first;
      freed_size += prev_it->second;
      RemoveFreeIntervalLocked(prev_it);
    }
  }
  if (next_it != free_by_addr_.end() && (freed_addr + freed_size) == next_it->first) {
    freed_size += next_it->second;
    RemoveFreeIntervalLocked(next_it);
  }

  InsertFreeIntervalLocked(freed_addr, freed_size);
  return true;
}

std::size_t GuestAllocator::UsedBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  return used_bytes_;
}

std::size_t GuestAllocator::PeakBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  return peak_bytes_;
}

std::size_t GuestAllocator::PoolSize() const noexcept {
  std::scoped_lock lock(mutex_);
  return pool_size_;
}

std::uint32_t GuestAllocator::GuestBase() const noexcept {
  std::scoped_lock lock(mutex_);
  return guest_base_;
}

std::size_t GuestAllocator::AllocationCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return allocation_count_;
}

std::size_t GuestAllocator::MetadataBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  constexpr std::size_t tree_node_overhead = 4U * sizeof(void*);
  constexpr std::size_t free_addr_node_bytes =
      sizeof(std::pair<const std::uint64_t, std::uint64_t>) + tree_node_overhead;
  constexpr std::size_t free_size_node_bytes =
      sizeof(std::pair<std::uint64_t, std::uint64_t>) + tree_node_overhead;
  constexpr std::size_t alloc_node_bytes =
      sizeof(std::pair<const std::uint32_t, std::uint64_t>) + (2U * sizeof(void*));
  return sizeof(GuestAllocator) + (free_by_addr_.size() * free_addr_node_bytes) +
         (free_by_size_.size() * free_size_node_bytes) + (allocations_.size() * alloc_node_bytes) +
         (allocations_.bucket_count() * sizeof(void*));
}

bool GuestAllocator::CheckIntegrity() const {
  std::scoped_lock lock(mutex_);
  if (!initialized_ || host_base_ == nullptr || pool_size_ == 0U) {
    return false;
  }
  if (free_by_addr_.size() != free_by_size_.size() || allocations_.size() != allocation_count_) {
    return false;
  }

  const auto pool_start = static_cast<std::uint64_t>(guest_base_);
  const std::uint64_t pool_end = pool_start + static_cast<std::uint64_t>(pool_size_);

  std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
  intervals.reserve(free_by_addr_.size() + allocations_.size());

  std::uint64_t prev_free_end = 0ULL;
  bool has_prev_free = false;
  std::uint64_t free_sum = 0ULL;
  for (const auto& [addr, sz] : free_by_addr_) {
    if (sz == 0ULL || addr < pool_start || addr > pool_end || (pool_end - addr) < sz) {
      return false;
    }
    if (free_by_size_.find(std::pair<std::uint64_t, std::uint64_t>{sz, addr}) ==
        free_by_size_.end()) {
      return false;
    }
    // Free intervals must be strictly non-adjacent (maximally coalesced).
    if (has_prev_free && prev_free_end >= addr) {
      return false;
    }
    prev_free_end = addr + sz;
    has_prev_free = true;
    free_sum += sz;
    intervals.emplace_back(addr, sz);
  }

  std::uint64_t used_sum = 0ULL;
  for (const auto& [addr, sz] : allocations_) {
    const auto addr64 = static_cast<std::uint64_t>(addr);
    if (sz == 0ULL || addr64 < pool_start || addr64 > pool_end || (pool_end - addr64) < sz) {
      return false;
    }
    used_sum += sz;
    intervals.emplace_back(addr64, sz);
  }

  if (used_sum != static_cast<std::uint64_t>(used_bytes_) ||
      (free_sum + used_sum) != static_cast<std::uint64_t>(pool_size_)) {
    return false;
  }

  std::ranges::sort(intervals);
  std::uint64_t cursor = pool_start;
  for (const auto& [addr, sz] : intervals) {
    if (addr != cursor) {
      return false;
    }
    cursor += sz;
  }
  return cursor == pool_end;
}

}  // namespace xello::memory
