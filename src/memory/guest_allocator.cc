// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/guest_allocator.h"

#include "xello/memory/memory.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <new>
#include <spdlog/spdlog.h>
#include <tlsf.h>

namespace xello::memory {

namespace {

inline constexpr std::size_t min_granule = 16U;
inline constexpr std::size_t min_pool_bytes = 64U;
inline constexpr std::uint64_t max_guest_alignment = 0x80000000ULL;  // 2 GiB
inline constexpr std::size_t initial_node_slab_bytes = 32U * 1024U;
inline constexpr std::size_t growth_node_slab_bytes = 64U * 1024U;
inline constexpr std::uint64_t small_block_threshold = 1ULL << 9U;  // 512 B

static_assert(alignof(std::uint64_t) >= 8U);

[[nodiscard]] constexpr std::uint64_t AlignUp64(std::uint64_t value,
                                                std::uint64_t alignment) noexcept {
  const std::uint64_t mask = alignment - 1ULL;
  return (value + mask) & ~mask;
}

[[nodiscard]] constexpr bool CanBlockFitAligned(std::uint64_t blk_addr, std::uint64_t blk_size,
                                                std::uint64_t alloc_size, std::uint64_t alignment,
                                                std::uint64_t* out_aligned_addr) noexcept {
  const std::uint64_t blk_end = blk_addr + blk_size;
  const std::uint64_t candidate = AlignUp64(blk_addr, alignment);
  if (candidate >= blk_addr && candidate <= blk_end && (blk_end - candidate) >= alloc_size &&
      candidate != 0ULL && candidate < virtual_address_space_size) {
    *out_aligned_addr = candidate;
    return true;
  }
  return false;
}

}  // namespace

GuestAllocator::~GuestAllocator() {
  Shutdown();
}

void GuestAllocator::ResetLocked() noexcept {
  initialized_ = false;
  memory_ = nullptr;
  host_base_ = nullptr;
  guest_base_ = 0U;
  pool_size_ = 0U;
  used_bytes_ = 0U;
  peak_bytes_ = 0U;
  allocation_count_ = 0U;
  live_node_count_ = 0U;
  head_phys_ = nullptr;
  tail_phys_ = nullptr;
  fl_bitmap_ = 0U;
  sl_bitmap_.fill(0U);
  for (auto& row : free_heads_) {
    row.fill(nullptr);
  }
  allocations_.clear();
  if (node_tlsf_ != nullptr) {
    tlsf_destroy(node_tlsf_);
    node_tlsf_ = nullptr;
  }
  node_pools_.clear();
  node_slabs_.clear();
  node_slab_bytes_ = 0U;
}

bool GuestAllocator::InitNodePoolLocked() {
  const std::size_t align = std::max<std::size_t>(tlsf_align_size(), sizeof(std::uint64_t));
  const auto ctrl_bytes = static_cast<std::size_t>(AlignUp64(tlsf_size(), align));
  const std::size_t min_bytes = ctrl_bytes + tlsf_pool_overhead() + tlsf_block_size_min() + 256U;
  const std::size_t slab_bytes = std::max(initial_node_slab_bytes, min_bytes);
  const std::size_t word_count = (slab_bytes + sizeof(std::uint64_t) - 1U) / sizeof(std::uint64_t);
  auto slab = std::make_unique<std::uint64_t[]>(word_count);
  const std::size_t actual_bytes = word_count * sizeof(std::uint64_t);
  auto* base_bytes = reinterpret_cast<std::uint8_t*>(slab.get());

  tlsf_t tlsf = tlsf_create(base_bytes);
  if (tlsf == nullptr) {
    return false;
  }
  pool_t pool = tlsf_add_pool(tlsf, base_bytes + ctrl_bytes, actual_bytes - ctrl_bytes);
  if (pool == nullptr) {
    tlsf_destroy(tlsf);
    return false;
  }

  node_tlsf_ = tlsf;
  node_pools_.push_back(pool);
  node_slabs_.push_back(std::move(slab));
  node_slab_bytes_ += actual_bytes;
  return true;
}

bool GuestAllocator::GrowNodePoolLocked() {
  if (node_tlsf_ == nullptr) {
    return false;
  }
  const std::size_t word_count =
      (growth_node_slab_bytes + sizeof(std::uint64_t) - 1U) / sizeof(std::uint64_t);
  auto slab = std::make_unique<std::uint64_t[]>(word_count);
  const std::size_t actual_bytes = word_count * sizeof(std::uint64_t);
  pool_t pool = tlsf_add_pool(node_tlsf_, slab.get(), actual_bytes);
  if (pool == nullptr) {
    return false;
  }
  node_pools_.push_back(pool);
  node_slabs_.push_back(std::move(slab));
  node_slab_bytes_ += actual_bytes;
  return true;
}

GuestAllocator::BlockNode* GuestAllocator::AllocNodeLocked() {
  if (node_tlsf_ == nullptr) {
    return nullptr;
  }
  void* mem = tlsf_malloc(node_tlsf_, sizeof(BlockNode));
  if (mem == nullptr) {
    if (!GrowNodePoolLocked()) {
      return nullptr;
    }
    mem = tlsf_malloc(node_tlsf_, sizeof(BlockNode));
    if (mem == nullptr) {
      return nullptr;
    }
  }
  ++live_node_count_;
  return ::new (mem) BlockNode{};
}

void GuestAllocator::FreeNodeLocked(BlockNode* node) noexcept {
  if (node == nullptr || node_tlsf_ == nullptr) {
    return;
  }
  node->~BlockNode();
  tlsf_free(node_tlsf_, node);
  if (live_node_count_ > 0U) {
    --live_node_count_;
  }
}

void GuestAllocator::MappingInsert(std::uint64_t size, std::uint32_t* out_fl,
                                   std::uint32_t* out_sl) noexcept {
  if (size < small_block_threshold) {
    *out_fl = 0U;
    *out_sl = static_cast<std::uint32_t>(size >> k_align_log2);
    return;
  }
  const std::uint32_t msb = 63U - static_cast<std::uint32_t>(std::countl_zero(size));
  *out_fl = msb - (k_fl_shift - 1U);
  *out_sl = static_cast<std::uint32_t>((size >> (msb - k_sl_log2)) & (k_sl_count - 1U));
}

void GuestAllocator::MappingSearch(std::uint64_t size, std::uint32_t* out_fl,
                                   std::uint32_t* out_sl) noexcept {
  if (size >= small_block_threshold) {
    const std::uint32_t msb = 63U - static_cast<std::uint32_t>(std::countl_zero(size));
    const std::uint64_t round = (1ULL << (msb - k_sl_log2)) - 1ULL;
    if ((size & round) != 0ULL) {
      size += round;
    }
  }
  MappingInsert(size, out_fl, out_sl);
}

void GuestAllocator::InsertFreeBlockLocked(BlockNode* block) noexcept {
  std::uint32_t fl = 0U;
  std::uint32_t sl = 0U;
  MappingInsert(block->size, &fl, &sl);
  if (fl >= k_fl_count) {
    fl = k_fl_count - 1U;
    sl = k_sl_count - 1U;
  }

  BlockNode* head = free_heads_[fl][sl];
  block->is_free = true;
  block->fl = static_cast<std::uint8_t>(fl);
  block->sl = static_cast<std::uint8_t>(sl);
  block->prev_free = nullptr;
  block->next_free = head;
  if (head != nullptr) {
    head->prev_free = block;
  }
  free_heads_[fl][sl] = block;
  fl_bitmap_ |= (1U << fl);
  sl_bitmap_[fl] |= (1U << sl);
}

void GuestAllocator::UnlinkFreeBlockLocked(BlockNode* block) noexcept {
  const std::uint32_t fl = block->fl;
  const std::uint32_t sl = block->sl;
  BlockNode* prev = block->prev_free;
  BlockNode* next = block->next_free;
  if (prev != nullptr) {
    prev->next_free = next;
  } else {
    free_heads_[fl][sl] = next;
  }
  if (next != nullptr) {
    next->prev_free = prev;
  }
  block->prev_free = nullptr;
  block->next_free = nullptr;
  block->is_free = false;

  if (free_heads_[fl][sl] == nullptr) {
    sl_bitmap_[fl] &= ~(1U << sl);
    if (sl_bitmap_[fl] == 0U) {
      fl_bitmap_ &= ~(1U << fl);
    }
  }
}

GuestAllocator::BlockNode* GuestAllocator::SearchSuitableBinLocked(
    std::uint32_t fl, std::uint32_t sl) const noexcept {
  if (fl >= k_fl_count) {
    return nullptr;
  }
  std::uint32_t sl_map = sl_bitmap_[fl] & (~0U << sl);
  if (sl_map == 0U) {
    if (fl + 1U >= k_fl_count) {
      return nullptr;
    }
    const std::uint32_t fl_map = fl_bitmap_ & (~0U << (fl + 1U));
    if (fl_map == 0U) {
      return nullptr;
    }
    fl = static_cast<std::uint32_t>(std::countr_zero(fl_map));
    sl_map = sl_bitmap_[fl];
  }
  sl = static_cast<std::uint32_t>(std::countr_zero(sl_map));
  return free_heads_[fl][sl];
}

GuestAllocator::BlockNode* GuestAllocator::FindSuitableFreeBlockLocked(
    std::uint64_t alloc_size, std::uint64_t alignment,
    std::uint64_t* out_aligned_addr) const noexcept {
  // Fast O(1) TLSF query: a block of size >= alloc_size + (alignment - min_granule) is guaranteed
  // to hold an aligned allocation of alloc_size bytes regardless of starting phase.
  const std::uint64_t align_slack = (alignment > min_granule) ? (alignment - min_granule) : 0ULL;
  const std::uint64_t guaranteed_size = alloc_size + align_slack;
  if (guaranteed_size <= virtual_address_space_size) {
    std::uint32_t fl = 0U;
    std::uint32_t sl = 0U;
    MappingSearch(guaranteed_size, &fl, &sl);
    if (BlockNode* blk = SearchSuitableBinLocked(fl, sl);
        blk != nullptr &&
        CanBlockFitAligned(blk->addr, blk->size, alloc_size, alignment, out_aligned_addr)) {
      return blk;
    }
  }

  // Exact-fit / already-aligned fallback: scan non-empty bins starting from MappingInsert(alloc)
  // via O(1) bitmap skips so tightly packed pools (e.g. 4 x 64 KiB aligned in 256 KiB or full-pool
  // reuse) achieve 0 bytes of wasted alignment padding and 0 false OOMs.
  std::uint32_t start_fl = 0U;
  std::uint32_t start_sl = 0U;
  MappingInsert(alloc_size, &start_fl, &start_sl);
  if (start_fl >= k_fl_count) {
    return nullptr;
  }

  std::uint32_t fl_map = fl_bitmap_ & (~0U << start_fl);
  while (fl_map != 0U) {
    const auto fl = static_cast<std::uint32_t>(std::countr_zero(fl_map));
    fl_map &= (fl_map - 1U);

    std::uint32_t sl_map = sl_bitmap_[fl];
    if (fl == start_fl) {
      sl_map &= (~0U << start_sl);
    }
    while (sl_map != 0U) {
      const auto sl = static_cast<std::uint32_t>(std::countr_zero(sl_map));
      sl_map &= (sl_map - 1U);

      for (BlockNode* blk = free_heads_[fl][sl]; blk != nullptr; blk = blk->next_free) {
        if (blk->size >= alloc_size &&
            CanBlockFitAligned(blk->addr, blk->size, alloc_size, alignment, out_aligned_addr)) {
          return blk;
        }
      }
    }
  }
  return nullptr;
}

bool GuestAllocator::Initialize(std::uint32_t guest_base, void* host_base, std::size_t pool_size) {
  std::scoped_lock lock(mutex_);
  ResetLocked();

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

  if (!InitNodePoolLocked()) {
    ResetLocked();
    return false;
  }

  BlockNode* initial = AllocNodeLocked();
  if (initial == nullptr) {
    ResetLocked();
    return false;
  }
  initial->addr = usable_guest_base;
  initial->size = static_cast<std::uint64_t>(usable_pool_size);

  host_base_ = raw_host_ptr + lead_pad;
  guest_base_ = static_cast<std::uint32_t>(usable_guest_base);
  pool_size_ = usable_pool_size;
  head_phys_ = initial;
  tail_phys_ = initial;
  InsertFreeBlockLocked(initial);
  initialized_ = true;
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
  ResetLocked();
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
  std::uint64_t aligned_addr = 0ULL;
  BlockNode* blk = FindSuitableFreeBlockLocked(alloc_size, align_u64, &aligned_addr);
  if (blk == nullptr) {
    return 0U;
  }

  const std::uint64_t orig_addr = blk->addr;
  const std::uint64_t orig_size = blk->size;
  const std::uint64_t prefix_size = aligned_addr - orig_addr;
  const std::uint64_t alloc_end = aligned_addr + alloc_size;
  const std::uint64_t suffix_size = (orig_addr + orig_size) - alloc_end;

  // Pre-allocate any split metadata nodes before mutating the free list so failure leaves the
  // allocator state 100% untouched.
  BlockNode* prefix_node = (prefix_size > 0ULL) ? AllocNodeLocked() : nullptr;
  if (prefix_size > 0ULL && prefix_node == nullptr) {
    return 0U;
  }
  BlockNode* suffix_node = (suffix_size > 0ULL) ? AllocNodeLocked() : nullptr;
  if (suffix_size > 0ULL && suffix_node == nullptr) {
    if (prefix_node != nullptr) {
      FreeNodeLocked(prefix_node);
    }
    return 0U;
  }

  UnlinkFreeBlockLocked(blk);

  if (prefix_node != nullptr) {
    prefix_node->addr = orig_addr;
    prefix_node->size = prefix_size;
    prefix_node->prev_phys = blk->prev_phys;
    prefix_node->next_phys = blk;
    if (blk->prev_phys != nullptr) {
      blk->prev_phys->next_phys = prefix_node;
    } else {
      head_phys_ = prefix_node;
    }
    blk->prev_phys = prefix_node;
    InsertFreeBlockLocked(prefix_node);
  }

  blk->addr = aligned_addr;
  blk->size = alloc_size;

  if (suffix_node != nullptr) {
    suffix_node->addr = alloc_end;
    suffix_node->size = suffix_size;
    suffix_node->prev_phys = blk;
    suffix_node->next_phys = blk->next_phys;
    if (blk->next_phys != nullptr) {
      blk->next_phys->prev_phys = suffix_node;
    } else {
      tail_phys_ = suffix_node;
    }
    blk->next_phys = suffix_node;
    InsertFreeBlockLocked(suffix_node);
  }

  const auto guest_addr = static_cast<std::uint32_t>(aligned_addr);
  allocations_.emplace(guest_addr, blk);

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

  BlockNode* blk = alloc_it->second;
  allocations_.erase(alloc_it);

  const std::uint64_t freed_size = blk->size;
  if (used_bytes_ >= static_cast<std::size_t>(freed_size)) {
    used_bytes_ -= static_cast<std::size_t>(freed_size);
  } else {
    used_bytes_ = 0U;
  }
  if (allocation_count_ > 0U) {
    --allocation_count_;
  }

  // O(1) immediate boundary-tag coalescing with adjacent left and right free blocks.
  if (blk->prev_phys != nullptr && blk->prev_phys->is_free) {
    BlockNode* prev = blk->prev_phys;
    UnlinkFreeBlockLocked(prev);
    prev->size += blk->size;
    prev->next_phys = blk->next_phys;
    if (blk->next_phys != nullptr) {
      blk->next_phys->prev_phys = prev;
    } else {
      tail_phys_ = prev;
    }
    FreeNodeLocked(blk);
    blk = prev;
  }

  if (blk->next_phys != nullptr && blk->next_phys->is_free) {
    BlockNode* next = blk->next_phys;
    UnlinkFreeBlockLocked(next);
    blk->size += next->size;
    blk->next_phys = next->next_phys;
    if (next->next_phys != nullptr) {
      next->next_phys->prev_phys = blk;
    } else {
      tail_phys_ = blk;
    }
    FreeNodeLocked(next);
  }

  InsertFreeBlockLocked(blk);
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
  constexpr std::size_t alloc_node_bytes =
      sizeof(std::pair<const std::uint32_t, BlockNode*>) + (2U * sizeof(void*));
  return sizeof(GuestAllocator) + node_slab_bytes_ + (allocations_.size() * alloc_node_bytes) +
         (allocations_.bucket_count() * sizeof(void*));
}

bool GuestAllocator::CheckIntegrity() const {
  std::scoped_lock lock(mutex_);
  if (!initialized_ || host_base_ == nullptr || pool_size_ == 0U || node_tlsf_ == nullptr ||
      head_phys_ == nullptr || tail_phys_ == nullptr) {
    return false;
  }
  if (allocations_.size() != allocation_count_) {
    return false;
  }

  // 1. Verify internal third_party/tlsf control & slab pool integrity.
  if (tlsf_check(node_tlsf_) != 0) {
    return false;
  }
  for (void* pool : node_pools_) {
    if (pool == nullptr || tlsf_check_pool(pool) != 0) {
      return false;
    }
  }

  const auto pool_start = static_cast<std::uint64_t>(guest_base_);
  const std::uint64_t pool_end = pool_start + static_cast<std::uint64_t>(pool_size_);

  // 2. Verify TLSF fl_bitmap / sl_bitmap / segregated free-list invariants.
  std::size_t free_list_nodes = 0U;
  std::uint64_t free_list_bytes = 0ULL;
  for (std::uint32_t fl = 0U; fl < k_fl_count; ++fl) {
    const bool fl_bit = (fl_bitmap_ & (1U << fl)) != 0U;
    if (fl_bit != (sl_bitmap_[fl] != 0U)) {
      return false;
    }
    for (std::uint32_t sl = 0U; sl < k_sl_count; ++sl) {
      const bool sl_bit = (sl_bitmap_[fl] & (1U << sl)) != 0U;
      const BlockNode* head = free_heads_[fl][sl];
      if (sl_bit != (head != nullptr)) {
        return false;
      }
      const BlockNode* prev = nullptr;
      for (const BlockNode* cur = head; cur != nullptr; cur = cur->next_free) {
        if (++free_list_nodes > live_node_count_) {
          return false;
        }
        if (!cur->is_free || cur->prev_free != prev || cur->fl != fl || cur->sl != sl) {
          return false;
        }
        std::uint32_t exp_fl = 0U;
        std::uint32_t exp_sl = 0U;
        MappingInsert(cur->size, &exp_fl, &exp_sl);
        if (exp_fl >= k_fl_count) {
          exp_fl = k_fl_count - 1U;
          exp_sl = k_sl_count - 1U;
        }
        if (exp_fl != fl || exp_sl != sl) {
          return false;
        }
        free_list_bytes += cur->size;
        prev = cur;
      }
    }
  }

  // 3. Walk physical doubly-linked block chain and verify exact partition & maximal coalescing.
  if (head_phys_->prev_phys != nullptr || tail_phys_->next_phys != nullptr) {
    return false;
  }
  std::uint64_t cursor = pool_start;
  std::uint64_t phys_free_bytes = 0ULL;
  std::uint64_t phys_used_bytes = 0ULL;
  std::size_t phys_free_nodes = 0U;
  std::size_t phys_used_nodes = 0U;
  std::size_t phys_total_nodes = 0U;
  const BlockNode* prev_phys = nullptr;

  for (const BlockNode* cur = head_phys_; cur != nullptr; cur = cur->next_phys) {
    if (++phys_total_nodes > live_node_count_) {
      return false;
    }
    if (cur->prev_phys != prev_phys || cur->addr != cursor || cur->size == 0ULL ||
        (cur->size & (min_granule - 1U)) != 0ULL || cur->addr > pool_end ||
        (pool_end - cur->addr) < cur->size) {
      return false;
    }
    if (cur->is_free) {
      if (prev_phys != nullptr && prev_phys->is_free) {
        return false;  // Adjacent free blocks must always be coalesced.
      }
      ++phys_free_nodes;
      phys_free_bytes += cur->size;
    } else {
      if (cur->prev_free != nullptr || cur->next_free != nullptr) {
        return false;
      }
      if (cur->addr >= virtual_address_space_size) {
        return false;
      }
      const auto it = allocations_.find(static_cast<std::uint32_t>(cur->addr));
      if (it == allocations_.end() || it->second != cur) {
        return false;
      }
      ++phys_used_nodes;
      phys_used_bytes += cur->size;
    }
    cursor += cur->size;
    prev_phys = cur;
  }

  return prev_phys == tail_phys_ && cursor == pool_end && phys_total_nodes == live_node_count_ &&
         phys_free_nodes == free_list_nodes && phys_free_bytes == free_list_bytes &&
         phys_used_nodes == allocation_count_ &&
         phys_used_bytes == static_cast<std::uint64_t>(used_bytes_) &&
         (phys_free_bytes + phys_used_bytes) == static_cast<std::uint64_t>(pool_size_);
}

}  // namespace xello::memory
