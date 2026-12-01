// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/memory.h"

#include <algorithm>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_inherit.h>
#include <mach/vm_prot.h>
#include <spdlog/spdlog.h>

namespace xello::memory {

namespace {

inline constexpr std::uint32_t virtual_heap_4k_base = 0x00000000U;
inline constexpr std::uint32_t virtual_heap_4k_size = 0x40000000U;  // 1 GiB

inline constexpr std::uint32_t virtual_heap_64k_base = 0x40000000U;
// Leaves [0x7F000000, 0x7FFFFFFF] (16 MiB) unallocated for Xenos GPU & XMA MMIO registers.
inline constexpr std::uint32_t virtual_heap_64k_size = 0x3F000000U;

inline constexpr std::uint32_t title_heap_base = 0x80000000U;
inline constexpr std::uint32_t title_heap_size = 0x20000000U;  // 512 MiB (0x82000000+ XEX2)

}  // namespace

Memory::~Memory() {
  Shutdown();
}

bool Memory::Initialize(const MemoryConfig& config) {
  if (initialized_) {
    Shutdown();
  }

  config_ = config;

  // 1. Allocate ONE dedicated, permanently PROT_READ | PROT_WRITE, 16 KiB-aligned 512 MiB
  //    physical RAM backing. NEVER call mprotect or mach_vm_protect on this mapping!
  mach_vm_address_t phys_addr = 0U;
  kern_return_t kr =
      ::mach_vm_allocate(mach_task_self(), &phys_addr, physical_ram_size, VM_FLAGS_ANYWHERE);
  if (kr != KERN_SUCCESS || phys_addr == 0U || (phys_addr % host_page_size_16k) != 0U) {
    spdlog::error("xello-memory: failed to allocate 512 MiB physical backing (kr={})", kr);
    if (phys_addr != 0U) {
      (void)::mach_vm_deallocate(mach_task_self(), phys_addr, physical_ram_size);
    }
    return false;
  }
  physical_ram_backing_rw_ =
      reinterpret_cast<std::uint8_t*>(phys_addr);  // NOLINT(performance-no-int-to-ptr)

  // 2. Reserve contiguous 4 GiB + 16 KiB guest virtual address space (VM_PROT_NONE).
  mach_vm_address_t va_addr = 0U;
  kr = ::mach_vm_allocate(mach_task_self(), &va_addr, virtual_reservation_size, VM_FLAGS_ANYWHERE);
  if (kr != KERN_SUCCESS || va_addr == 0U || (va_addr % host_page_size_16k) != 0U) {
    spdlog::error("xello-memory: failed to reserve 4 GiB + 16 KiB virtual space (kr={})", kr);
    if (va_addr != 0U) {
      (void)::mach_vm_deallocate(mach_task_self(), va_addr, virtual_reservation_size);
    }
    Shutdown();
    return false;
  }
  virtual_membase_ = reinterpret_cast<std::uint8_t*>(va_addr);  // NOLINT(performance-no-int-to-ptr)

  kr = ::mach_vm_protect(mach_task_self(), va_addr, virtual_reservation_size, FALSE, VM_PROT_NONE);
  if (kr != KERN_SUCCESS) {
    spdlog::error("xello-memory: failed to set VM_PROT_NONE on virtual reservation (kr={})", kr);
    Shutdown();
    return false;
  }

  // 3. Establish zero-copy mach_vm_remap aliases onto physical_ram_backing_rw_:
  //    - 0xA0000000..0xBFFFFFFF (64 KiB physical mirror, 512 MiB)
  //    - 0xC0000000..0xDFFFFFFF (16 MiB physical mirror, 512 MiB)
  //    - 0xE0000000..0xFFFFFFFF (4 KiB physical mirror base, 512 MiB)
  //    - 0x100000000..0x100003FFF (16 KiB wrap-around tail aliasing physical[0..16383] so
  //      branchless +0x1000 on 0xFFFFF000 maps seamlessly to physical 0x00000000)
  const bool mirrors_ok =
      MapPhysicalMirror(physical_mirror_64k_base, 0ULL, physical_ram_size) &&
      MapPhysicalMirror(physical_mirror_16m_base, 0ULL, physical_ram_size) &&
      MapPhysicalMirror(physical_mirror_4k_base, 0ULL, physical_ram_size) &&
      MapPhysicalMirror(virtual_address_space_size, 0ULL, virtual_guard_tail_size);
  if (!mirrors_ok) {
    spdlog::error("xello-memory: failed to establish zero-copy mach_vm_remap physical mirrors");
    Shutdown();
    return false;
  }

  // 4. Initialize 4 MiB ShadowPageTable, 128 KiB DirtyTracker, MmioRegistry, and guest heaps.
  shadow_page_table_.Clear();
  dirty_tracker_ = std::make_unique<DirtyTracker>();
  mmio_registry_.Clear();

  virtual_heap_4k_ = std::make_unique<VirtualHeap>(
      virtual_heap_4k_base, virtual_heap_4k_size, guest_page_size_4k, virtual_membase_,
      &shadow_page_table_, config_.scribble_heap, config_.protect_zero);

  virtual_heap_64k_ = std::make_unique<VirtualHeap>(
      virtual_heap_64k_base, virtual_heap_64k_size, guest_page_size_64k, virtual_membase_,
      &shadow_page_table_, config_.scribble_heap, false);

  title_heap_ = std::make_unique<VirtualHeap>(title_heap_base, title_heap_size, guest_page_size_4k,
                                              virtual_membase_, &shadow_page_table_,
                                              config_.scribble_heap, false);

  physical_heap_ = std::make_unique<PhysicalHeap>(physical_ram_backing_rw_, &shadow_page_table_,
                                                  dirty_tracker_.get(), config_.scribble_heap);

  initialized_ = true;
  return true;
}

void Memory::Shutdown() {
  initialized_ = false;

  physical_heap_.reset();
  title_heap_.reset();
  virtual_heap_64k_.reset();
  virtual_heap_4k_.reset();
  dirty_tracker_.reset();
  mmio_registry_.Clear();
  shadow_page_table_.Clear();

  if (virtual_membase_ != nullptr) {
    const auto va_addr = reinterpret_cast<mach_vm_address_t>(virtual_membase_);
    (void)::mach_vm_deallocate(mach_task_self(), va_addr, virtual_reservation_size);
    virtual_membase_ = nullptr;
  }

  if (physical_ram_backing_rw_ != nullptr) {
    const auto phys_addr = reinterpret_cast<mach_vm_address_t>(physical_ram_backing_rw_);
    (void)::mach_vm_deallocate(mach_task_self(), phys_addr, physical_ram_size);
    physical_ram_backing_rw_ = nullptr;
  }
}

bool Memory::MapPhysicalMirror(std::uint64_t virtual_offset, std::uint64_t physical_offset,
                               std::uint64_t size) {
  const auto expected_dst = reinterpret_cast<mach_vm_address_t>(virtual_membase_ + virtual_offset);
  mach_vm_address_t dst = expected_dst;
  const auto src = reinterpret_cast<mach_vm_address_t>(physical_ram_backing_rw_ + physical_offset);
  vm_prot_t cur_prot = VM_PROT_NONE;
  vm_prot_t max_prot = VM_PROT_NONE;

  const kern_return_t kr =
      ::mach_vm_remap(mach_task_self(), &dst, size, 0U, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                      mach_task_self(), src, FALSE, &cur_prot, &max_prot, VM_INHERIT_NONE);
  if (kr != KERN_SUCCESS || dst != expected_dst) {
    spdlog::error("xello-memory: mach_vm_remap failed at offset=0x{:X} size=0x{:X} (kr={})",
                  virtual_offset, size, kr);
    return false;
  }

  const auto required_prot =
      static_cast<unsigned>(VM_PROT_READ) | static_cast<unsigned>(VM_PROT_WRITE);
  const auto cur_mask = static_cast<unsigned>(cur_prot);
  const auto max_mask = static_cast<unsigned>(max_prot);
  if ((cur_mask & required_prot) != required_prot || (max_mask & required_prot) != required_prot) {
    spdlog::error(
        "xello-memory: mach_vm_remap prot mismatch at offset=0x{:X} (cur=0x{:X}, max=0x{:X})",
        virtual_offset, cur_mask, max_mask);
    return false;
  }

  return true;
}

void Memory::CopyToGuest(std::uint32_t guest_addr, const void* src, std::size_t size) {
  if (size == 0U || src == nullptr || !initialized_) {
    return;
  }

  const auto* src_bytes = static_cast<const std::uint8_t*>(src);
  std::uint64_t cur_va = guest_addr;
  std::size_t remaining = size;

  // Segment 1: Virtual address space (< 0xA0000000) — no DirtyTracker updates.
  if (cur_va < physical_mirror_64k_base) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining, static_cast<std::size_t>(physical_mirror_64k_base - cur_va));
    std::memcpy(virtual_membase_ + cur_va, src_bytes, chunk);
    src_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }

  // Segment 2: 0xA0000000..0xBFFFFFFF and 0xC0000000..0xDFFFFFFF direct physical mirrors.
  while (remaining > 0U && cur_va < physical_mirror_4k_base) {
    const std::uint64_t mirror_end =
        (cur_va < physical_mirror_16m_base) ? physical_mirror_16m_base : physical_mirror_4k_base;
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(mirror_end - cur_va));
    const auto phys = static_cast<std::uint32_t>(cur_va) & physical_address_mask;
    std::memcpy(physical_ram_backing_rw_ + phys, src_bytes, chunk);
    if (dirty_tracker_ != nullptr) {
      dirty_tracker_->MarkRangeDirty(phys, static_cast<std::uint32_t>(chunk));
    }
    src_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }

  // Segment 3: 0xE0000000..0xFFFFFFFF (+0x1000 physical mirror with 512 MiB wrap-around).
  if (remaining > 0U) {
    std::uint32_t phys = PhysicalMirrorToPhysical(static_cast<std::uint32_t>(cur_va));
    while (remaining > 0U) {
      const std::size_t chunk =
          std::min<std::size_t>(remaining, static_cast<std::size_t>(physical_ram_size - phys));
      std::memcpy(physical_ram_backing_rw_ + phys, src_bytes, chunk);
      if (dirty_tracker_ != nullptr) {
        dirty_tracker_->MarkRangeDirty(phys, static_cast<std::uint32_t>(chunk));
      }
      src_bytes += chunk;
      remaining -= chunk;
      phys = 0U;
    }
  }
}

void Memory::CopyFromGuest(void* dst, std::uint32_t guest_addr, std::size_t size) const {
  if (size == 0U || dst == nullptr || !initialized_) {
    return;
  }

  auto* dst_bytes = static_cast<std::uint8_t*>(dst);
  std::uint64_t cur_va = guest_addr;
  std::size_t remaining = size;

  if (cur_va < physical_mirror_64k_base) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining, static_cast<std::size_t>(physical_mirror_64k_base - cur_va));
    std::memcpy(dst_bytes, virtual_membase_ + cur_va, chunk);
    dst_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }

  while (remaining > 0U && cur_va < physical_mirror_4k_base) {
    const std::uint64_t mirror_end =
        (cur_va < physical_mirror_16m_base) ? physical_mirror_16m_base : physical_mirror_4k_base;
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(mirror_end - cur_va));
    const auto phys = static_cast<std::uint32_t>(cur_va) & physical_address_mask;
    std::memcpy(dst_bytes, physical_ram_backing_rw_ + phys, chunk);
    dst_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }

  if (remaining > 0U) {
    std::uint32_t phys = PhysicalMirrorToPhysical(static_cast<std::uint32_t>(cur_va));
    while (remaining > 0U) {
      const std::size_t chunk =
          std::min<std::size_t>(remaining, static_cast<std::size_t>(physical_ram_size - phys));
      std::memcpy(dst_bytes, physical_ram_backing_rw_ + phys, chunk);
      dst_bytes += chunk;
      remaining -= chunk;
      phys = 0U;
    }
  }
}

void Memory::FillGuest(std::uint32_t guest_addr, std::uint8_t value, std::size_t size) {
  if (size == 0U || !initialized_) {
    return;
  }

  std::uint64_t cur_va = guest_addr;
  std::size_t remaining = size;

  if (cur_va < physical_mirror_64k_base) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining, static_cast<std::size_t>(physical_mirror_64k_base - cur_va));
    std::memset(virtual_membase_ + cur_va, value, chunk);
    cur_va += chunk;
    remaining -= chunk;
  }

  while (remaining > 0U && cur_va < physical_mirror_4k_base) {
    const std::uint64_t mirror_end =
        (cur_va < physical_mirror_16m_base) ? physical_mirror_16m_base : physical_mirror_4k_base;
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(mirror_end - cur_va));
    const auto phys = static_cast<std::uint32_t>(cur_va) & physical_address_mask;
    std::memset(physical_ram_backing_rw_ + phys, value, chunk);
    if (dirty_tracker_ != nullptr) {
      dirty_tracker_->MarkRangeDirty(phys, static_cast<std::uint32_t>(chunk));
    }
    cur_va += chunk;
    remaining -= chunk;
  }

  if (remaining > 0U) {
    std::uint32_t phys = PhysicalMirrorToPhysical(static_cast<std::uint32_t>(cur_va));
    while (remaining > 0U) {
      const std::size_t chunk =
          std::min<std::size_t>(remaining, static_cast<std::size_t>(physical_ram_size - phys));
      std::memset(physical_ram_backing_rw_ + phys, value, chunk);
      if (dirty_tracker_ != nullptr) {
        dirty_tracker_->MarkRangeDirty(phys, static_cast<std::uint32_t>(chunk));
      }
      remaining -= chunk;
      phys = 0U;
    }
  }
}

void Memory::ZeroGuest(std::uint32_t guest_addr, std::size_t size) {
  FillGuest(guest_addr, 0U, size);
}

Heap* Memory::LookupHeap(std::uint32_t guest_addr) noexcept {
  if (!initialized_) {
    return nullptr;
  }
  if (guest_addr < virtual_heap_64k_base) {
    return virtual_heap_4k_.get();
  }
  if (guest_addr < mmio_region_base) {
    return virtual_heap_64k_.get();
  }
  if (guest_addr < title_heap_base) {
    // [0x7F000000, 0x7FFFFFFF] is reserved for hardware MMIO registers.
    return nullptr;
  }
  if (guest_addr < physical_mirror_64k_base) {
    return title_heap_.get();
  }
  return physical_heap_.get();
}

const Heap* Memory::LookupHeap(std::uint32_t guest_addr) const noexcept {
  if (!initialized_) {
    return nullptr;
  }
  if (guest_addr < virtual_heap_64k_base) {
    return virtual_heap_4k_.get();
  }
  if (guest_addr < mmio_region_base) {
    return virtual_heap_64k_.get();
  }
  if (guest_addr < title_heap_base) {
    return nullptr;
  }
  if (guest_addr < physical_mirror_64k_base) {
    return title_heap_.get();
  }
  return physical_heap_.get();
}

std::uint32_t Memory::AllocateVirtual(std::uint32_t size, std::uint32_t alignment,
                                      PageAccess access, bool use_64k_heap, AllocationFlags flags) {
  if (!initialized_) {
    return 0U;
  }
  VirtualHeap& heap = use_64k_heap ? *virtual_heap_64k_ : *virtual_heap_4k_;
  return heap.Allocate(size, alignment, access, flags);
}

std::uint32_t Memory::AllocatePhysical(std::uint32_t size, std::uint32_t alignment,
                                       PageAccess access, PhysicalMirror mirror,
                                       AllocationFlags flags) {
  if (!initialized_) {
    return 0U;
  }
  return physical_heap_->AllocateInMirror(mirror, size, alignment, access, flags);
}

bool Memory::AllocateAt(std::uint32_t guest_addr, std::uint32_t size, PageAccess access) {
  Heap* heap = LookupHeap(guest_addr);
  return heap != nullptr && heap->AllocateAt(guest_addr, size, access);
}

bool Memory::Deallocate(std::uint32_t guest_addr, std::uint32_t* out_size) {
  Heap* heap = LookupHeap(guest_addr);
  return heap != nullptr && heap->Deallocate(guest_addr, out_size);
}

bool Memory::Protect(std::uint32_t guest_addr, std::uint32_t size, PageAccess new_access,
                     PageAccess* out_old_access) {
  Heap* heap = LookupHeap(guest_addr);
  return heap != nullptr && heap->Protect(guest_addr, size, new_access, out_old_access);
}

std::uint32_t Memory::QuerySize(std::uint32_t guest_addr) const {
  const Heap* heap = LookupHeap(guest_addr);
  return heap != nullptr ? heap->QuerySize(guest_addr) : 0U;
}

PageAccess Memory::QueryProtect(std::uint32_t guest_addr) const {
  const Heap* heap = LookupHeap(guest_addr);
  return heap != nullptr ? heap->QueryProtect(guest_addr) : PageAccess::kNoAccess;
}

std::size_t Memory::TotalMetadataBytes() const noexcept {
  std::size_t total = sizeof(Memory);
  total += ShadowPageTable::MetadataBytes();
  if (dirty_tracker_) {
    total += DirtyTracker::MetadataBytes();
  }
  total += mmio_registry_.MetadataBytes();
  if (virtual_heap_4k_) {
    total += virtual_heap_4k_->MetadataBytes();
  }
  if (virtual_heap_64k_) {
    total += virtual_heap_64k_->MetadataBytes();
  }
  if (title_heap_) {
    total += title_heap_->MetadataBytes();
  }
  if (physical_heap_) {
    total += physical_heap_->MetadataBytes();
  }
  return total;
}

}  // namespace xello::memory
