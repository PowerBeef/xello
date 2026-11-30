// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/memory/guest_allocator.h"

#include "xmetal/memory/memory.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <tlsf.h>

namespace xmetal::memory {

GuestAllocator::~GuestAllocator() {
  Shutdown();
}

bool GuestAllocator::Initialize(std::uint32_t guest_base, void* host_base, std::size_t pool_size) {
  std::scoped_lock lock(mutex_);
  if (tlsf_ != nullptr) {
    tlsf_destroy(tlsf_);
    tlsf_ = nullptr;
    pool_ = nullptr;
  }

  memory_ = nullptr;
  host_base_ = nullptr;
  guest_base_ = 0U;
  pool_size_ = 0U;
  used_bytes_ = 0U;
  peak_bytes_ = 0U;
  allocation_count_ = 0U;
  misaligned_blocks_.clear();

  if (host_base == nullptr) {
    return false;
  }

  const std::size_t min_align = tlsf_align_size();
  const std::size_t min_pool_bytes = tlsf_pool_overhead() + tlsf_block_size_min();
  if (pool_size < min_pool_bytes) {
    return false;
  }
  if (static_cast<std::uint64_t>(guest_base) + pool_size > virtual_address_space_size) {
    return false;
  }

  // Align the pool start up to tlsf_align_size() if caller passed an unaligned host pointer.
  auto* raw_host_ptr = static_cast<std::uint8_t*>(host_base);
  const auto raw_host = reinterpret_cast<std::uintptr_t>(raw_host_ptr);
  const std::uintptr_t aligned_host = (raw_host + min_align - 1U) & ~(min_align - 1U);
  const auto lead_pad = static_cast<std::size_t>(aligned_host - raw_host);
  if (lead_pad >= pool_size || (pool_size - lead_pad) < min_pool_bytes) {
    return false;
  }

  const std::size_t usable_pool_size = (pool_size - lead_pad) & ~(min_align - 1U);
  if (usable_pool_size < min_pool_bytes) {
    return false;
  }

  // Allocate TLSF control structure strictly in host memory (isolated from guest writes).
  const std::size_t control_bytes = tlsf_size();
  control_storage_.assign(control_bytes + min_align, 0U);
  const auto raw_ctrl = reinterpret_cast<std::uintptr_t>(control_storage_.data());
  const std::uintptr_t aligned_ctrl = (raw_ctrl + min_align - 1U) & ~(min_align - 1U);
  const auto ctrl_pad = static_cast<std::size_t>(aligned_ctrl - raw_ctrl);

  tlsf_t instance = tlsf_create(control_storage_.data() + ctrl_pad);
  if (instance == nullptr) {
    control_storage_.clear();
    return false;
  }

  std::uint8_t* aligned_host_ptr = raw_host_ptr + lead_pad;
  pool_t pool = tlsf_add_pool(instance, aligned_host_ptr, usable_pool_size);
  if (pool == nullptr) {
    tlsf_destroy(instance);
    control_storage_.clear();
    return false;
  }

  tlsf_ = instance;
  pool_ = pool;
  host_base_ = aligned_host_ptr;
  guest_base_ = guest_base + static_cast<std::uint32_t>(lead_pad);
  pool_size_ = usable_pool_size;
  return true;
}

bool GuestAllocator::Initialize(Memory& memory, std::uint32_t guest_base, std::uint32_t pool_size) {
  if (!memory.IsInitialized() || pool_size == 0U) {
    return false;
  }
  if (static_cast<std::uint64_t>(guest_base) + pool_size > virtual_address_space_size) {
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
  if (tlsf_ != nullptr) {
    tlsf_destroy(tlsf_);
    tlsf_ = nullptr;
    pool_ = nullptr;
  }
  control_storage_.clear();
  memory_ = nullptr;
  host_base_ = nullptr;
  guest_base_ = 0U;
  pool_size_ = 0U;
  used_bytes_ = 0U;
  peak_bytes_ = 0U;
  allocation_count_ = 0U;
  misaligned_blocks_.clear();
}

bool GuestAllocator::IsInitialized() const noexcept {
  std::scoped_lock lock(mutex_);
  return tlsf_ != nullptr;
}

std::uint32_t GuestAllocator::Allocate(std::size_t size, std::size_t alignment) {
  if (size == 0U) {
    return 0U;
  }

  const std::size_t min_align = tlsf_align_size();
  const std::size_t effective_align =
      (alignment == 0U) ? min_align : std::max(alignment, min_align);
  if (!std::has_single_bit(effective_align)) {
    return 0U;
  }

  std::scoped_lock lock(mutex_);
  if (tlsf_ == nullptr) {
    return 0U;
  }

  const auto host_addr = reinterpret_cast<std::uintptr_t>(host_base_);
  const std::size_t align_mask = effective_align - 1U;
  const bool bases_congruent = ((host_addr & align_mask) == (guest_base_ & align_mask));

  void* raw_block = nullptr;
  std::uint32_t guest_addr = 0U;

  if (bases_congruent) {
    raw_block = (effective_align <= min_align) ? tlsf_malloc(tlsf_, size)
                                               : tlsf_memalign(tlsf_, effective_align, size);
    if (raw_block == nullptr) {
      return 0U;
    }
    const auto offset =
        static_cast<std::size_t>(static_cast<std::uint8_t*>(raw_block) - host_base_);
    guest_addr = guest_base_ + static_cast<std::uint32_t>(offset);
  } else {
    // Fallback when host_base_ and guest_base_ differ modulo requested alignment.
    if (size > pool_size_ || effective_align > pool_size_) {
      return 0U;
    }
    raw_block = tlsf_malloc(tlsf_, size + effective_align);
    if (raw_block == nullptr) {
      return 0U;
    }
    const auto raw_offset =
        static_cast<std::size_t>(static_cast<std::uint8_t*>(raw_block) - host_base_);
    const std::uint32_t raw_guest = guest_base_ + static_cast<std::uint32_t>(raw_offset);
    guest_addr = (raw_guest + static_cast<std::uint32_t>(align_mask)) &
                 ~static_cast<std::uint32_t>(align_mask);
    misaligned_blocks_.emplace(guest_addr, raw_block);
  }

  const std::size_t block_bytes = tlsf_block_size(raw_block);
  used_bytes_ += block_bytes;
  peak_bytes_ = std::max(peak_bytes_, used_bytes_);
  ++allocation_count_;

  if (memory_ != nullptr && Memory::IsPhysicalMirrorAddress(guest_addr)) {
    const std::uint32_t phys = Memory::PhysicalMirrorToPhysical(guest_addr);
    memory_->dirty_tracker().MarkRangeDirty(phys, static_cast<std::uint32_t>(size));
  }

  return guest_addr;
}

void GuestAllocator::Free(std::uint32_t guest_addr) {
  if (guest_addr == 0U) {
    return;
  }

  std::scoped_lock lock(mutex_);
  if (tlsf_ == nullptr) {
    return;
  }
  if (guest_addr < guest_base_ || static_cast<std::uint64_t>(guest_addr) >=
                                      static_cast<std::uint64_t>(guest_base_) + pool_size_) {
    return;
  }

  void* raw_block = nullptr;
  if (!misaligned_blocks_.empty()) {
    const auto it = misaligned_blocks_.find(guest_addr);
    if (it != misaligned_blocks_.end()) {
      raw_block = it->second;
      misaligned_blocks_.erase(it);
    }
  }
  if (raw_block == nullptr) {
    const std::uint32_t offset = guest_addr - guest_base_;
    raw_block = host_base_ + offset;
  }

  const std::size_t block_bytes = tlsf_block_size(raw_block);
  tlsf_free(tlsf_, raw_block);

  if (used_bytes_ >= block_bytes) {
    used_bytes_ -= block_bytes;
  } else {
    used_bytes_ = 0U;
  }
  if (allocation_count_ > 0U) {
    --allocation_count_;
  }
}

std::size_t GuestAllocator::UsedBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  return used_bytes_;
}

std::size_t GuestAllocator::PeakBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  return peak_bytes_;
}

std::size_t GuestAllocator::AllocationCount() const noexcept {
  std::scoped_lock lock(mutex_);
  return allocation_count_;
}

std::size_t GuestAllocator::MetadataBytes() const noexcept {
  std::scoped_lock lock(mutex_);
  return sizeof(GuestAllocator) + control_storage_.capacity() +
         (misaligned_blocks_.size() * (sizeof(std::uint32_t) + (3U * sizeof(void*))));
}

bool GuestAllocator::CheckIntegrity() const {
  std::scoped_lock lock(mutex_);
  if (tlsf_ == nullptr || pool_ == nullptr) {
    return false;
  }
  return tlsf_check(tlsf_) == 0 && tlsf_check_pool(pool_) == 0;
}

}  // namespace xmetal::memory
