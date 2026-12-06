// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/memory.h"

#include "xello/base/cvar.h"

#include <algorithm>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_inherit.h>
#include <mach/vm_prot.h>
#include <spdlog/spdlog.h>

namespace xello::memory {

namespace {

constexpr std::string_view k_cvar_protect_zero = "memory.protect_zero";
constexpr std::string_view k_cvar_scribble_heap = "memory.scribble_heap";

inline constexpr std::uint32_t virtual_heap_4k_base = 0x00000000U;
inline constexpr std::uint32_t virtual_heap_4k_size = 0x40000000U;  // 1 GiB

inline constexpr std::uint32_t virtual_heap_64k_base = 0x40000000U;
// Leaves [0x7F000000, 0x7FFFFFFF] (16 MiB) unallocated for Xenos GPU & XMA MMIO registers.
inline constexpr std::uint32_t virtual_heap_64k_size = 0x3F000000U;

inline constexpr std::uint32_t title_heap_base = 0x80000000U;
inline constexpr std::uint32_t title_heap_size = 0x20000000U;  // 512 MiB (0x82000000+ XEX2)

void ReadMmioRangeBigEndian(const MmioRegistry& mmio, std::uint32_t guest_addr, std::uint8_t* dst,
                            std::size_t size) noexcept {
  std::size_t pos = 0U;
  while (pos < size) {
    const auto cur = static_cast<std::uint32_t>(guest_addr + pos);
    if ((cur & 3U) == 0U && (size - pos) >= 4U && !mmio.HasTypedCallbacks(cur)) {
      std::uint32_t hv = 0U;
      (void)mmio.Read32(cur, &hv);
      const std::uint32_t raw_be = std::byteswap(hv);
      std::memcpy(dst + pos, &raw_be, 4U);
      pos += 4U;
    } else {
      std::uint8_t byte_val = 0U;
      (void)mmio.Read8(cur, &byte_val);
      dst[pos] = byte_val;
      ++pos;
    }
  }
}

void WriteMmioRangeBigEndian(MmioRegistry& mmio, std::uint32_t guest_addr, const std::uint8_t* src,
                             std::size_t size) noexcept {
  std::size_t pos = 0U;
  while (pos < size) {
    const auto cur = static_cast<std::uint32_t>(guest_addr + pos);
    if ((cur & 3U) == 0U && (size - pos) >= 4U && !mmio.HasTypedCallbacks(cur)) {
      std::uint32_t raw_be = 0U;
      std::memcpy(&raw_be, src + pos, 4U);
      (void)mmio.Write32(cur, std::byteswap(raw_be));
      pos += 4U;
    } else if (mmio.HasTypedCallbacks(cur)) {
      (void)mmio.Write8(cur, src[pos]);
      ++pos;
    } else {
      const std::uint32_t aligned = cur & ~3U;
      std::uint32_t hv = 0U;
      (void)mmio.Read32(aligned, &hv);
      while (pos < size && ((static_cast<std::uint32_t>(guest_addr + pos) & ~3U) == aligned)) {
        const std::uint32_t byte_idx = static_cast<std::uint32_t>(guest_addr + pos) & 3U;
        const std::uint32_t shift = (3U - byte_idx) * 8U;
        hv = (hv & ~(0xFFU << shift)) | (static_cast<std::uint32_t>(src[pos]) << shift);
        ++pos;
      }
      (void)mmio.Write32(aligned, hv);
    }
  }
}

}  // namespace

void RegisterMemoryCVars() {
  auto& reg = base::CVarRegistry::Instance();
  if (!reg.Find(k_cvar_protect_zero).has_value()) {
    (void)reg.Register<bool>("memory", "protect_zero", true, "Guard guest page 0x00000000");
  }
  if (!reg.Find(k_cvar_scribble_heap).has_value()) {
    (void)reg.Register<bool>("memory", "scribble_heap", false,
                             "Fill new guest allocations with 0xCD");
  }
}

MemoryConfig MemoryConfig::FromCVars() {
  return FromCVars(MemoryConfig{});
}

MemoryConfig MemoryConfig::FromCVars(const MemoryConfig& fallback) {
  RegisterMemoryCVars();
  const auto& reg = base::CVarRegistry::Instance();
  MemoryConfig cfg = fallback;
  if (const auto pz = reg.Get<bool>(k_cvar_protect_zero); pz.has_value()) {
    cfg.protect_zero = *pz;
  }
  if (const auto sh = reg.Get<bool>(k_cvar_scribble_heap); sh.has_value()) {
    cfg.scribble_heap = *sh;
  }
  return cfg;
}

Memory::Memory() {
  RegisterMemoryCVars();
}

Memory::~Memory() {
  Shutdown();
}

bool Memory::Initialize() {
  return Initialize(MemoryConfig::FromCVars());
}

bool Memory::Initialize(const MemoryConfig& config) {
  RegisterMemoryCVars();
  if (initialized_) {
    Shutdown();
  }

  MemoryConfig effective = config;
  const auto& reg = base::CVarRegistry::Instance();
  if (const auto pz = reg.Find(k_cvar_protect_zero); pz.has_value() &&
                                                     pz->source != base::CVarSource::kDefault &&
                                                     pz->type == base::CVarType::kBool) {
    effective.protect_zero = std::get<bool>(pz->value);
  }
  if (const auto sh = reg.Find(k_cvar_scribble_heap); sh.has_value() &&
                                                      sh->source != base::CVarSource::kDefault &&
                                                      sh->type == base::CVarType::kBool) {
    effective.scribble_heap = std::get<bool>(sh->value);
  }
  config_ = effective;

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

  // Explicitly lock [virtual_membase_ + 0x7F000000, +16 MiB) as VM_PROT_NONE for CPU-OPT-6
  // fastmem MMIO trap recovery. Strictly inside the unbacked virtual MMIO hole — physical RAM
  // backing is NEVER touched by mach_vm_protect!
  kr = ::mach_vm_protect(mach_task_self(), va_addr + mmio_region_base, mmio_region_size, FALSE,
                         VM_PROT_NONE);
  if (kr != KERN_SUCCESS) {
    spdlog::error("xello-memory: failed to guard 0x7F000000 MMIO window as VM_PROT_NONE (kr={})",
                  kr);
    Shutdown();
    return false;
  }
  fastmem_mmio_guard_active_ = true;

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

void Memory::SetProtectZero(bool enabled) {
  config_.protect_zero = enabled;
  if (initialized_ && virtual_heap_4k_) {
    virtual_heap_4k_->SetProtectZero(enabled);
  }
}

void Memory::SetScribbleHeap(bool enabled) {
  config_.scribble_heap = enabled;
  if (!initialized_) {
    return;
  }
  if (virtual_heap_4k_) {
    virtual_heap_4k_->SetScribbleHeap(enabled);
  }
  if (virtual_heap_64k_) {
    virtual_heap_64k_->SetScribbleHeap(enabled);
  }
  if (title_heap_) {
    title_heap_->SetScribbleHeap(enabled);
  }
  if (physical_heap_) {
    physical_heap_->SetScribbleHeap(enabled);
  }
}

void Memory::Shutdown() {
  initialized_ = false;
  fastmem_mmio_guard_active_ = false;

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

  // Segment 1: Virtual address space (< 0xA0000000) — no DirtyTracker updates; route the
  // VM_PROT_NONE [0x7F000000, 0x7FFFFFFF] fastmem MMIO window cleanly through MmioRegistry, and
  // route any guarded 16 KiB host page slice transparently through its permanently-RW alias.
  if (remaining > 0U && cur_va < mmio_region_base) {
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(mmio_region_base - cur_va));
    if (!WriteGuardedVirtualBytes(static_cast<std::uint32_t>(cur_va), src_bytes, chunk)) {
      std::memcpy(virtual_membase_ + cur_va, src_bytes, chunk);
    }
    src_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }
  if (remaining > 0U && cur_va < title_heap_base) {
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(title_heap_base - cur_va));
    WriteMmioRangeBigEndian(mmio_registry_, static_cast<std::uint32_t>(cur_va), src_bytes, chunk);
    src_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }
  if (remaining > 0U && cur_va < physical_mirror_64k_base) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining, static_cast<std::size_t>(physical_mirror_64k_base - cur_va));
    if (!WriteGuardedVirtualBytes(static_cast<std::uint32_t>(cur_va), src_bytes, chunk)) {
      std::memcpy(virtual_membase_ + cur_va, src_bytes, chunk);
    }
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

  if (remaining > 0U && cur_va < mmio_region_base) {
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(mmio_region_base - cur_va));
    if (!ReadGuardedVirtualBytes(static_cast<std::uint32_t>(cur_va), dst_bytes, chunk)) {
      std::memcpy(dst_bytes, virtual_membase_ + cur_va, chunk);
    }
    dst_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }
  if (remaining > 0U && cur_va < title_heap_base) {
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(title_heap_base - cur_va));
    ReadMmioRangeBigEndian(mmio_registry_, static_cast<std::uint32_t>(cur_va), dst_bytes, chunk);
    dst_bytes += chunk;
    cur_va += chunk;
    remaining -= chunk;
  }
  if (remaining > 0U && cur_va < physical_mirror_64k_base) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining, static_cast<std::size_t>(physical_mirror_64k_base - cur_va));
    if (!ReadGuardedVirtualBytes(static_cast<std::uint32_t>(cur_va), dst_bytes, chunk)) {
      std::memcpy(dst_bytes, virtual_membase_ + cur_va, chunk);
    }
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

  if (remaining > 0U && cur_va < mmio_region_base) {
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(mmio_region_base - cur_va));
    if (!FillGuardedVirtualBytes(static_cast<std::uint32_t>(cur_va), value, chunk)) {
      std::memset(virtual_membase_ + cur_va, value, chunk);
    }
    cur_va += chunk;
    remaining -= chunk;
  }
  if (remaining > 0U && cur_va < title_heap_base) {
    const std::size_t chunk =
        std::min<std::size_t>(remaining, static_cast<std::size_t>(title_heap_base - cur_va));
    const std::uint32_t fill32 = static_cast<std::uint32_t>(value) * 0x01010101U;
    std::size_t pos = 0U;
    while (pos < chunk) {
      const auto cur = static_cast<std::uint32_t>(cur_va + pos);
      if ((cur & 3U) == 0U && (chunk - pos) >= 4U) {
        (void)mmio_registry_.Write32(cur, fill32);
        pos += 4U;
      } else {
        WriteMmioRangeBigEndian(mmio_registry_, cur, &value, 1U);
        ++pos;
      }
    }
    cur_va += chunk;
    remaining -= chunk;
  }
  if (remaining > 0U && cur_va < physical_mirror_64k_base) {
    const std::size_t chunk = std::min<std::size_t>(
        remaining, static_cast<std::size_t>(physical_mirror_64k_base - cur_va));
    if (!FillGuardedVirtualBytes(static_cast<std::uint32_t>(cur_va), value, chunk)) {
      std::memset(virtual_membase_ + cur_va, value, chunk);
    }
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

bool Memory::SetGuardPage(std::uint32_t guest_addr, std::uint32_t size, bool guard) {
  if (!initialized_ || guest_addr >= physical_mirror_64k_base) {
    return false;
  }
  Heap* heap = LookupHeap(guest_addr);
  if (heap == nullptr || heap->Type() != HeapType::kVirtual) {
    return false;
  }
  return static_cast<VirtualHeap*>(heap)->SetGuardPage(guest_addr, size, guard);
}

bool Memory::ConsumeGuardPage(std::uint32_t guest_addr) {
  if (!initialized_ || guest_addr >= physical_mirror_64k_base) {
    return false;
  }
  Heap* heap = LookupHeap(guest_addr);
  if (heap == nullptr || heap->Type() != HeapType::kVirtual) {
    return false;
  }
  return static_cast<VirtualHeap*>(heap)->ConsumeGuardPage(guest_addr);
}

bool Memory::ReadGuardedVirtualBytes(std::uint32_t guest_addr, void* dst,
                                     std::size_t size) const noexcept {
  if (!initialized_ || dst == nullptr || size == 0U || guest_addr >= physical_mirror_64k_base) {
    return false;
  }
  const std::uint64_t end =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size,
                              static_cast<std::uint64_t>(physical_mirror_64k_base));
  const std::uint64_t first_host =
      static_cast<std::uint64_t>(guest_addr) & ~static_cast<std::uint64_t>(host_page_size_16k - 1U);
  bool any_guarded = false;
  for (std::uint64_t p = first_host; p < end; p += host_page_size_16k) {
    if (shadow_page_table_.HasGuardedSubPageInHostPage16K(static_cast<std::uint32_t>(p))) {
      any_guarded = true;
      break;
    }
  }
  if (!any_guarded) {
    return false;
  }

  auto* out = static_cast<std::uint8_t*>(dst);
  std::uint64_t cur = guest_addr;
  auto rem = static_cast<std::size_t>(end - guest_addr);
  while (rem > 0U) {
    const Heap* heap = LookupHeap(static_cast<std::uint32_t>(cur));
    if (heap == nullptr || heap->Type() != HeapType::kVirtual) {
      return false;
    }
    const auto* vheap = static_cast<const VirtualHeap*>(heap);
    const std::uint64_t heap_end =
        static_cast<std::uint64_t>(vheap->HeapBase()) + vheap->HeapSize();
    const std::size_t chunk = std::min<std::size_t>(rem, static_cast<std::size_t>(heap_end - cur));
    if (!vheap->ReadGuardedBytes(static_cast<std::uint32_t>(cur), out, chunk)) {
      return false;
    }
    out += chunk;
    cur += chunk;
    rem -= chunk;
  }
  return true;
}

bool Memory::WriteGuardedVirtualBytes(std::uint32_t guest_addr, const void* src,
                                      std::size_t size) noexcept {
  if (!initialized_ || src == nullptr || size == 0U || guest_addr >= physical_mirror_64k_base) {
    return false;
  }
  const std::uint64_t end =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size,
                              static_cast<std::uint64_t>(physical_mirror_64k_base));
  const std::uint64_t first_host =
      static_cast<std::uint64_t>(guest_addr) & ~static_cast<std::uint64_t>(host_page_size_16k - 1U);
  bool any_guarded = false;
  for (std::uint64_t p = first_host; p < end; p += host_page_size_16k) {
    if (shadow_page_table_.HasGuardedSubPageInHostPage16K(static_cast<std::uint32_t>(p))) {
      any_guarded = true;
      break;
    }
  }
  if (!any_guarded) {
    return false;
  }

  const auto* in = static_cast<const std::uint8_t*>(src);
  std::uint64_t cur = guest_addr;
  auto rem = static_cast<std::size_t>(end - guest_addr);
  while (rem > 0U) {
    Heap* heap = LookupHeap(static_cast<std::uint32_t>(cur));
    if (heap == nullptr || heap->Type() != HeapType::kVirtual) {
      return false;
    }
    auto* vheap = static_cast<VirtualHeap*>(heap);
    const std::uint64_t heap_end =
        static_cast<std::uint64_t>(vheap->HeapBase()) + vheap->HeapSize();
    const std::size_t chunk = std::min<std::size_t>(rem, static_cast<std::size_t>(heap_end - cur));
    if (!vheap->WriteGuardedBytes(static_cast<std::uint32_t>(cur), in, chunk)) {
      return false;
    }
    in += chunk;
    cur += chunk;
    rem -= chunk;
  }
  return true;
}

bool Memory::FillGuardedVirtualBytes(std::uint32_t guest_addr, std::uint8_t value,
                                     std::size_t size) noexcept {
  if (!initialized_ || size == 0U || guest_addr >= physical_mirror_64k_base) {
    return false;
  }
  const std::uint64_t end =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size,
                              static_cast<std::uint64_t>(physical_mirror_64k_base));
  const std::uint64_t first_host =
      static_cast<std::uint64_t>(guest_addr) & ~static_cast<std::uint64_t>(host_page_size_16k - 1U);
  bool any_guarded = false;
  for (std::uint64_t p = first_host; p < end; p += host_page_size_16k) {
    if (shadow_page_table_.HasGuardedSubPageInHostPage16K(static_cast<std::uint32_t>(p))) {
      any_guarded = true;
      break;
    }
  }
  if (!any_guarded) {
    return false;
  }

  std::uint64_t cur = guest_addr;
  auto rem = static_cast<std::size_t>(end - guest_addr);
  while (rem > 0U) {
    Heap* heap = LookupHeap(static_cast<std::uint32_t>(cur));
    if (heap == nullptr || heap->Type() != HeapType::kVirtual) {
      return false;
    }
    auto* vheap = static_cast<VirtualHeap*>(heap);
    const std::uint64_t heap_end =
        static_cast<std::uint64_t>(vheap->HeapBase()) + vheap->HeapSize();
    const std::size_t chunk = std::min<std::size_t>(rem, static_cast<std::size_t>(heap_end - cur));
    if (!vheap->FillGuardedBytes(static_cast<std::uint32_t>(cur), value, chunk)) {
      return false;
    }
    cur += chunk;
    rem -= chunk;
  }
  return true;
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
