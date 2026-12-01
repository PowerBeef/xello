// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>

namespace xello::memory {

class Memory;

// Out-of-band host-side guest heap allocator for kernel shims, KPCR/KTHREAD blocks,
// XMA context buffers, and internal staging metadata.
// All block, free-list, and allocation metadata resides exclusively in host memory keyed by
// guest addresses — zero host pointers or headers are ever stored inside guest-writable RAM.
class GuestAllocator {
 public:
  GuestAllocator() = default;
  ~GuestAllocator();

  GuestAllocator(const GuestAllocator&) = delete;
  GuestAllocator& operator=(const GuestAllocator&) = delete;
  GuestAllocator(GuestAllocator&&) = delete;
  GuestAllocator& operator=(GuestAllocator&&) = delete;

  // Initializes the allocator pool over a host buffer mapped to guest_base.
  // Never reads or writes to host_base (all allocator metadata is kept out-of-band in host RAM).
  [[nodiscard]] bool Initialize(std::uint32_t guest_base, void* host_base, std::size_t pool_size);

  // Initializes the allocator pool over an already-allocated region in Memory.
  [[nodiscard]] bool Initialize(Memory& memory, std::uint32_t guest_base, std::uint32_t pool_size);

  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;

  // Allocates size bytes with power-of-2 alignment (default 16 bytes, native support for 64 KiB
  // and any power-of-2 alignment with zero wasted alignment padding).
  // Returns the guest address, or 0 if out of memory / invalid arguments.
  [[nodiscard]] std::uint32_t Allocate(std::size_t size, std::size_t alignment = 16U);

  // Frees a previously allocated guest address (0 is a safe no-op returning false).
  // Unallocated, interior, out-of-range, or double-freed addresses are rejected cleanly with a
  // warning log and return false without corrupting allocator state.
  bool Free(std::uint32_t guest_addr);

  [[nodiscard]] std::size_t UsedBytes() const noexcept;
  [[nodiscard]] std::size_t PeakBytes() const noexcept;
  [[nodiscard]] std::size_t PoolSize() const noexcept;
  [[nodiscard]] std::uint32_t GuestBase() const noexcept;
  [[nodiscard]] std::size_t AllocationCount() const noexcept;
  [[nodiscard]] std::size_t MetadataBytes() const noexcept;

  // Verifies host-side allocator free-interval, coalescing, and allocation partition invariants.
  [[nodiscard]] bool CheckIntegrity() const;

 private:
  void InsertFreeIntervalLocked(std::uint64_t addr, std::uint64_t size);
  void RemoveFreeIntervalLocked(std::map<std::uint64_t, std::uint64_t>::iterator addr_it);

  mutable std::mutex mutex_;
  bool initialized_ = false;
  Memory* memory_ = nullptr;
  std::uint8_t* host_base_ = nullptr;
  std::uint32_t guest_base_ = 0U;
  std::size_t pool_size_ = 0U;
  std::size_t used_bytes_ = 0U;
  std::size_t peak_bytes_ = 0U;
  std::size_t allocation_count_ = 0U;

  // Maximally coalesced free intervals keyed by 64-bit guest start address -> byte length.
  std::map<std::uint64_t, std::uint64_t> free_by_addr_;
  // Size-ordered index of the same free intervals: {byte length, guest start address}.
  std::set<std::pair<std::uint64_t, std::uint64_t>> free_by_size_;
  // Live allocations keyed by exact 32-bit guest address -> allocated byte length.
  std::unordered_map<std::uint32_t, std::uint64_t> allocations_;
};

}  // namespace xello::memory
