// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace xmetal::memory {

class Memory;

// Deterministic O(1) TLSF (Two-Level Segregated Fit) guest heap allocator for kernel shims,
// KPCR/KTHREAD blocks, XMA context buffers, and internal staging metadata.
class GuestAllocator {
 public:
  GuestAllocator() = default;
  ~GuestAllocator();

  GuestAllocator(const GuestAllocator&) = delete;
  GuestAllocator& operator=(const GuestAllocator&) = delete;
  GuestAllocator(GuestAllocator&&) = delete;
  GuestAllocator& operator=(GuestAllocator&&) = delete;

  // Initializes the TLSF pool over a host buffer mapped to guest_base.
  // The TLSF control structure is stored in host heap memory (never inside guest memory).
  [[nodiscard]] bool Initialize(std::uint32_t guest_base, void* host_base, std::size_t pool_size);

  // Initializes the TLSF pool over an already-allocated region in Memory.
  [[nodiscard]] bool Initialize(Memory& memory, std::uint32_t guest_base, std::uint32_t pool_size);

  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;

  // Allocates size bytes with power-of-2 alignment (default 16 bytes).
  // Returns the guest address, or 0 if out of memory / invalid arguments.
  [[nodiscard]] std::uint32_t Allocate(std::size_t size, std::size_t alignment = 16U);

  // Frees a previously allocated guest address (0 is a safe no-op).
  void Free(std::uint32_t guest_addr);

  [[nodiscard]] std::size_t UsedBytes() const noexcept;
  [[nodiscard]] std::size_t PeakBytes() const noexcept;
  [[nodiscard]] std::size_t PoolSize() const noexcept { return pool_size_; }
  [[nodiscard]] std::uint32_t GuestBase() const noexcept { return guest_base_; }
  [[nodiscard]] std::size_t AllocationCount() const noexcept;
  [[nodiscard]] std::size_t MetadataBytes() const noexcept;

  // Runs TLSF internal pool consistency verification.
  [[nodiscard]] bool CheckIntegrity() const;

 private:
  mutable std::mutex mutex_;
  std::vector<std::uint8_t> control_storage_;
  void* tlsf_ = nullptr;
  void* pool_ = nullptr;
  Memory* memory_ = nullptr;
  std::uint8_t* host_base_ = nullptr;
  std::uint32_t guest_base_ = 0U;
  std::size_t pool_size_ = 0U;
  std::size_t used_bytes_ = 0U;
  std::size_t peak_bytes_ = 0U;
  std::size_t allocation_count_ = 0U;
  // Fallback map used only when caller requests alignment exceeding host/guest base congruence.
  std::unordered_map<std::uint32_t, void*> misaligned_blocks_;
};

}  // namespace xmetal::memory
