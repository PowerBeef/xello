// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/memory/dirty_tracker.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace xello::memory {

enum class HeapType : std::uint8_t {
  kVirtual = 0U,
  kPhysical = 1U,
};

enum class PhysicalMirror : std::uint8_t {
  kMirror64K = 0U,  // 0xA0000000..0xBFFFFFFF (64 KiB logical pages)
  kMirror16M = 1U,  // 0xC0000000..0xDFFFFFFF (16 MiB logical pages)
  kMirror4K = 2U,   // 0xE0000000..0xFFFFFFFF (4 KiB logical pages, +0x1000 physical offset)
};

struct AllocationFlags {
  bool top_down = false;
  // Align non-fixed allocations to 16 KiB host boundaries when guest flags allow, preventing
  // adjacent 4 KiB allocations from sharing a single Apple Silicon 16 KiB host page.
  bool align_to_host_16k = true;
  bool zero_initialize = true;
};

// Abstract base class for Xbox 360 virtual and physical guest memory heaps.
class Heap {
 public:
  static constexpr std::uint8_t scribble_byte = 0xCDU;

  virtual ~Heap() = default;

  Heap(const Heap&) = delete;
  Heap& operator=(const Heap&) = delete;
  Heap(Heap&&) = delete;
  Heap& operator=(Heap&&) = delete;

  [[nodiscard]] virtual HeapType Type() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t HeapBase() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t HeapSize() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t PageSize() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t TotalPageCount() const noexcept = 0;
  [[nodiscard]] virtual std::uint32_t AllocatedPageCount() const noexcept = 0;
  [[nodiscard]] virtual std::size_t MetadataBytes() const noexcept = 0;
  [[nodiscard]] virtual bool ContainsAddress(std::uint32_t guest_address) const noexcept = 0;

  // Allocates a region of at least size bytes. Returns the guest base address or 0 on failure.
  [[nodiscard]] virtual std::uint32_t Allocate(std::uint32_t size, std::uint32_t alignment,
                                               PageAccess access, AllocationFlags flags = {}) = 0;

  // Allocates a fixed guest address range [guest_address, guest_address + aligned_size).
  [[nodiscard]] virtual bool AllocateAt(std::uint32_t guest_address, std::uint32_t size,
                                        PageAccess access) = 0;

  // Deallocates a previous allocation starting at guest_address.
  virtual bool Deallocate(std::uint32_t guest_address, std::uint32_t* out_size = nullptr) = 0;

  // Updates logical 4 KiB guest permissions (and synced host 16 KiB permissions on VirtualHeap).
  virtual bool Protect(std::uint32_t guest_address, std::uint32_t size, PageAccess new_access,
                       PageAccess* out_old_access = nullptr) = 0;

  // Returns the remaining size (in bytes, from guest_address's page to the end of the allocation)
  // of the allocation containing guest_address, matching Xbox 360 MmQueryAllocationSize / PFN-end
  // walk semantics, or 0 if guest_address is unallocated.
  [[nodiscard]] virtual std::uint32_t QuerySize(std::uint32_t guest_address) const = 0;

  // Returns the logical 4 KiB PageAccess of guest_address.
  [[nodiscard]] virtual PageAccess QueryProtect(std::uint32_t guest_address) const = 0;

 protected:
  Heap() = default;
};

// Manages a contiguous guest virtual region inside virtual_membase_ (< 0xA0000000).
// Decouples 4 KiB logical guest permissions (ShadowPageTable) from Apple Silicon 16 KiB host
// protections (mach_vm_protect union across each host page's 4 sub-pages).
class VirtualHeap final : public Heap {
 public:
  VirtualHeap(std::uint32_t heap_base, std::uint32_t heap_size, std::uint32_t page_size,
              std::uint8_t* virtual_membase, ShadowPageTable* shadow_table, bool scribble_heap,
              bool protect_zero = false);
  ~VirtualHeap() override;

  [[nodiscard]] HeapType Type() const noexcept override { return HeapType::kVirtual; }
  [[nodiscard]] std::uint32_t HeapBase() const noexcept override { return heap_base_; }
  [[nodiscard]] std::uint32_t HeapSize() const noexcept override { return heap_size_; }
  [[nodiscard]] std::uint32_t PageSize() const noexcept override { return page_size_; }
  [[nodiscard]] std::uint32_t TotalPageCount() const noexcept override { return total_pages_; }
  [[nodiscard]] std::uint32_t AllocatedPageCount() const noexcept override;
  [[nodiscard]] std::size_t MetadataBytes() const noexcept override;
  [[nodiscard]] bool ContainsAddress(std::uint32_t guest_address) const noexcept override;

  [[nodiscard]] std::uint32_t Allocate(std::uint32_t size, std::uint32_t alignment,
                                       PageAccess access, AllocationFlags flags = {}) override;
  [[nodiscard]] bool AllocateAt(std::uint32_t guest_address, std::uint32_t size,
                                PageAccess access) override;
  bool Deallocate(std::uint32_t guest_address, std::uint32_t* out_size = nullptr) override;
  bool Protect(std::uint32_t guest_address, std::uint32_t size, PageAccess new_access,
               PageAccess* out_old_access = nullptr) override;
  [[nodiscard]] std::uint32_t QuerySize(std::uint32_t guest_address) const override;
  [[nodiscard]] PageAccess QueryProtect(std::uint32_t guest_address) const override;

  [[nodiscard]] bool IsZeroPageProtected() const noexcept;
  void SetProtectZero(bool enabled) noexcept;
  void SetScribbleHeap(bool enabled) noexcept;
  [[nodiscard]] bool IsScribbleHeapEnabled() const noexcept;

  // [P1-MEM-06]: Sets or clears 4 KiB PAGE_GUARD on allocated pages and syncs 16 KiB host page
  // VM_PROT_NONE intersection + permanently-RW alias for valid sibling 4 KiB sub-pages.
  bool SetGuardPage(std::uint32_t guest_address, std::uint32_t size, bool guard);

  // Atomically clears a one-shot 4 KiB PAGE_GUARD flag at `guest_address` (excluding permanent
  // protect_zero page 0 with kNoAccess) and restores 16 KiB host protections if unguarded.
  bool ConsumeGuardPage(std::uint32_t guest_address);

  // Thread-safe access to bytes inside 16 KiB host pages restricted to VM_PROT_NONE by a sibling
  // guarded 4 KiB sub-page, using the permanently-RW Mach VM alias with zero TOCTOU race.
  [[nodiscard]] bool ReadGuardedBytes(std::uint32_t guest_address, void* dst,
                                      std::size_t size) const noexcept;
  [[nodiscard]] bool WriteGuardedBytes(std::uint32_t guest_address, const void* src,
                                       std::size_t size) noexcept;
  [[nodiscard]] bool FillGuardedBytes(std::uint32_t guest_address, std::uint8_t value,
                                      std::size_t size) noexcept;

 private:
  struct AllocationRecord {
    std::uint32_t first_page = 0U;
    std::uint32_t page_count = 0U;
  };

  [[nodiscard]] bool IsRangeFreeLocked(std::uint32_t first_page,
                                       std::uint32_t page_count) const noexcept;
  void MarkBitmapRangeLocked(std::uint32_t first_page, std::uint32_t page_count,
                             bool allocated) noexcept;
  [[nodiscard]] bool FindFreeRangeLocked(std::uint32_t page_count, std::uint32_t page_alignment,
                                         bool top_down,
                                         std::uint32_t* out_first_page) const noexcept;
  void CommitAllocationLocked(std::uint32_t first_page, std::uint32_t page_count, PageAccess access,
                              bool zero_or_scribble);
  void SyncHostProtectionRangeLocked(std::uint32_t guest_start, std::uint32_t byte_size) noexcept;
  [[nodiscard]] std::uint8_t* EnsureGuardedHostAliasLocked(
      std::uint32_t host_page_16k_index) noexcept;
  void ReleaseGuardedHostAliasLocked(std::uint32_t host_page_16k_index) noexcept;

  std::uint32_t heap_base_ = 0U;
  std::uint32_t heap_size_ = 0U;
  std::uint32_t page_size_ = guest_page_size_4k;
  std::uint32_t page_shift_ = guest_page_shift_4k;
  std::uint32_t total_pages_ = 0U;
  std::uint8_t* virtual_membase_ = nullptr;
  ShadowPageTable* shadow_table_ = nullptr;
  bool scribble_heap_ = false;
  bool protect_zero_ = false;
  bool page_zero_explicitly_protected_ = false;

  mutable std::mutex mutex_;
  std::vector<std::uint64_t> allocated_bitmap_;
  std::map<std::uint32_t, AllocationRecord> allocations_;
  // Permanently-RW 16 KiB Mach VM aliases for 16 KiB host pages restricted to VM_PROT_NONE by a
  // guarded 4 KiB sub-page (keyed by guest_addr >> host_page_shift_16k).
  std::unordered_map<std::uint32_t, std::uint8_t*> guarded_host_aliases_;
  std::uint32_t allocated_pages_ = 0U;
  std::uint32_t next_search_page_ = 0U;
};

// Manages the unified 512 MiB physical RAM pool aliased across all three guest mirrors
// (0xA0000000 64 KiB, 0xC0000000 16 MiB, 0xE0000000 4 KiB +0x1000).
// INVARIANT: PhysicalHeap NEVER calls mprotect or mach_vm_protect on physical_ram_backing_rw_
// (or its mirrors), guaranteeing zero-copy Metal 4.1 MTLBuffer safety and zero SIGSEGV storms.
class PhysicalHeap final : public Heap {
 public:
  PhysicalHeap(std::uint8_t* physical_ram_backing_rw, ShadowPageTable* shadow_table,
               DirtyTracker* dirty_tracker, bool scribble_heap);
  ~PhysicalHeap() override = default;

  [[nodiscard]] HeapType Type() const noexcept override { return HeapType::kPhysical; }
  [[nodiscard]] std::uint32_t HeapBase() const noexcept override {
    return physical_mirror_64k_base;
  }
  [[nodiscard]] std::uint32_t HeapSize() const noexcept override {
    return static_cast<std::uint32_t>(physical_ram_size);
  }
  [[nodiscard]] std::uint32_t PageSize() const noexcept override { return guest_page_size_4k; }
  [[nodiscard]] std::uint32_t TotalPageCount() const noexcept override {
    return physical_page_count_4k;
  }
  [[nodiscard]] std::uint32_t AllocatedPageCount() const noexcept override;
  [[nodiscard]] std::size_t MetadataBytes() const noexcept override;
  [[nodiscard]] bool ContainsAddress(std::uint32_t guest_address) const noexcept override;

  // Allocates in the default 0xA0000000 mirror.
  [[nodiscard]] std::uint32_t Allocate(std::uint32_t size, std::uint32_t alignment,
                                       PageAccess access, AllocationFlags flags = {}) override;

  // Allocates from the unified 512 MiB physical pool and returns a guest address in `mirror`.
  [[nodiscard]] std::uint32_t AllocateInMirror(PhysicalMirror mirror, std::uint32_t size,
                                               std::uint32_t alignment, PageAccess access,
                                               AllocationFlags flags = {});

  [[nodiscard]] bool AllocateAt(std::uint32_t guest_address, std::uint32_t size,
                                PageAccess access) override;
  bool Deallocate(std::uint32_t guest_address, std::uint32_t* out_size = nullptr) override;
  bool Protect(std::uint32_t guest_address, std::uint32_t size, PageAccess new_access,
               PageAccess* out_old_access = nullptr) override;
  [[nodiscard]] std::uint32_t QuerySize(std::uint32_t guest_address) const override;
  [[nodiscard]] PageAccess QueryProtect(std::uint32_t guest_address) const override;

  void SetScribbleHeap(bool enabled) noexcept;
  [[nodiscard]] bool IsScribbleHeapEnabled() const noexcept;

  [[nodiscard]] static constexpr std::uint32_t MirrorAddressToPhysical(
      std::uint32_t guest_address) noexcept {
    const std::uint32_t adjusted = (guest_address >= physical_mirror_4k_base)
                                       ? (guest_address + physical_mirror_4k_offset)
                                       : guest_address;
    return adjusted & physical_address_mask;
  }

  [[nodiscard]] static constexpr std::uint32_t PhysicalToMirrorAddress(
      std::uint32_t phys_addr, PhysicalMirror mirror) noexcept {
    const std::uint32_t phys = phys_addr & physical_address_mask;
    switch (mirror) {
      case PhysicalMirror::kMirror64K:
        return physical_mirror_64k_base | phys;
      case PhysicalMirror::kMirror16M:
        return physical_mirror_16m_base | phys;
      case PhysicalMirror::kMirror4K:
        return physical_mirror_4k_base |
               ((phys - physical_mirror_4k_offset) & physical_address_mask);
    }
    return physical_mirror_64k_base | phys;
  }

 private:
  struct PhysicalAllocationRecord {
    std::uint32_t first_phys_page = 0U;
    std::uint32_t page_count = 0U;
    PhysicalMirror mirror = PhysicalMirror::kMirror64K;
  };

  [[nodiscard]] static constexpr PhysicalMirror MirrorForAddress(
      std::uint32_t guest_address) noexcept {
    if (guest_address >= physical_mirror_4k_base) {
      return PhysicalMirror::kMirror4K;
    }
    if (guest_address >= physical_mirror_16m_base) {
      return PhysicalMirror::kMirror16M;
    }
    return PhysicalMirror::kMirror64K;
  }

  [[nodiscard]] bool IsRangeFreeLocked(std::uint32_t first_page,
                                       std::uint32_t page_count) const noexcept;
  void MarkBitmapRangeLocked(std::uint32_t first_page, std::uint32_t page_count,
                             bool allocated) noexcept;
  void UpdateShadowMirrorsLocked(std::uint32_t first_phys_page, std::uint32_t page_count,
                                 ShadowPageEntry entry) noexcept;

  std::uint8_t* physical_ram_backing_rw_ = nullptr;
  ShadowPageTable* shadow_table_ = nullptr;
  DirtyTracker* dirty_tracker_ = nullptr;
  bool scribble_heap_ = false;

  mutable std::mutex mutex_;
  std::vector<std::uint64_t> allocated_bitmap_;
  std::map<std::uint32_t, PhysicalAllocationRecord> allocations_;  // Keyed by first_phys_page
  std::uint32_t allocated_pages_ = 0U;
  std::uint32_t next_search_page_ = 16U;  // Skip first 64 KiB on non-fixed allocations
};

}  // namespace xello::memory
