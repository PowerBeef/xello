// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace xello::memory {

class Memory;

// Out-of-band host-side O(1) Two-Level Segregated Fit (TLSF) guest heap allocator for kernel
// shims, KPCR/KTHREAD blocks, XMA context buffers, and internal staging metadata.
// All block headers, TLSF bitmaps, segregated free lists, and allocation metadata reside
// exclusively in host memory (backed by third_party/tlsf host slabs) — zero host pointers or
// headers are ever read from or written to guest-writable RAM.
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

  // Verifies host-side TLSF bitmaps, segregated free lists, host tlsf slab integrity, and
  // maximally coalesced physical interval partition invariants.
  [[nodiscard]] bool CheckIntegrity() const;

 private:
  static constexpr std::uint32_t k_align_log2 = 4U;  // 16-byte minimum granule
  static constexpr std::uint32_t k_sl_log2 = 5U;     // 32 second-level linear subdivisions
  static constexpr std::uint32_t k_sl_count = 1U << k_sl_log2;
  static constexpr std::uint32_t k_fl_shift = k_align_log2 + k_sl_log2;  // 9 -> small < 512 B
  static constexpr std::uint32_t k_fl_count = 25U;  // Covers [16 B .. 4 GiB] in O(1)

  struct BlockNode {
    std::uint64_t addr = 0ULL;
    std::uint64_t size = 0ULL;
    BlockNode* prev_phys = nullptr;
    BlockNode* next_phys = nullptr;
    BlockNode* prev_free = nullptr;
    BlockNode* next_free = nullptr;
    bool is_free = false;
    std::uint8_t fl = 0U;
    std::uint8_t sl = 0U;
  };

  void ResetLocked() noexcept;
  [[nodiscard]] bool InitNodePoolLocked();
  [[nodiscard]] bool GrowNodePoolLocked();
  [[nodiscard]] BlockNode* AllocNodeLocked();
  void FreeNodeLocked(BlockNode* node) noexcept;

  static void MappingInsert(std::uint64_t size, std::uint32_t* out_fl,
                            std::uint32_t* out_sl) noexcept;
  static void MappingSearch(std::uint64_t size, std::uint32_t* out_fl,
                            std::uint32_t* out_sl) noexcept;

  void InsertFreeBlockLocked(BlockNode* block) noexcept;
  void UnlinkFreeBlockLocked(BlockNode* block) noexcept;
  [[nodiscard]] BlockNode* SearchSuitableBinLocked(std::uint32_t fl,
                                                   std::uint32_t sl) const noexcept;
  [[nodiscard]] BlockNode* FindSuitableFreeBlockLocked(
      std::uint64_t alloc_size, std::uint64_t alignment,
      std::uint64_t* out_aligned_addr) const noexcept;

  mutable std::mutex mutex_;
  bool initialized_ = false;
  Memory* memory_ = nullptr;
  std::uint8_t* host_base_ = nullptr;
  std::uint32_t guest_base_ = 0U;
  std::size_t pool_size_ = 0U;
  std::size_t used_bytes_ = 0U;
  std::size_t peak_bytes_ = 0U;
  std::size_t allocation_count_ = 0U;
  std::size_t live_node_count_ = 0U;

  // Out-of-band host slab pool managed by third_party/tlsf (opaque tlsf_t / pool_t handles so
  // <tlsf.h> stays strictly PRIVATE in src/memory/guest_allocator.cc).
  void* node_tlsf_ = nullptr;
  std::vector<void*> node_pools_;
  std::vector<std::unique_ptr<std::uint64_t[]>> node_slabs_;
  std::size_t node_slab_bytes_ = 0U;

  // Physical doubly-linked list spanning [guest_base_, guest_base_ + pool_size_) for O(1)
  // immediate boundary-tag coalescing.
  BlockNode* head_phys_ = nullptr;
  BlockNode* tail_phys_ = nullptr;

  // O(1) TLSF two-level bitmaps & intrusive segregated free lists.
  std::uint32_t fl_bitmap_ = 0U;
  std::array<std::uint32_t, k_fl_count> sl_bitmap_{};
  std::array<std::array<BlockNode*, k_sl_count>, k_fl_count> free_heads_{};

  // O(1) live allocation lookup keyed by exact 32-bit guest address -> host BlockNode*.
  std::unordered_map<std::uint32_t, BlockNode*> allocations_;
};

}  // namespace xello::memory
