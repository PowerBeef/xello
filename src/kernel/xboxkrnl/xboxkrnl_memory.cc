// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/heap.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

namespace xello::kernel::xboxkrnl {

namespace {

struct VirtualRegionRecord {
  std::uint32_t base = 0U;
  std::uint32_t size = 0U;
  std::uint32_t alloc_protect = 0U;
};

struct VirtualRegionRegistry {
  std::mutex mutex;
  std::unordered_map<const KernelState*, std::map<std::uint32_t, VirtualRegionRecord>> by_kernel;
};

VirtualRegionRegistry& GlobalVirtualRegions() {
  static VirtualRegionRegistry reg;
  return reg;
}

void RecordVirtualRegion(const KernelState& ks, std::uint32_t base, std::uint32_t size,
                         std::uint32_t alloc_protect) {
  VirtualRegionRegistry& reg = GlobalVirtualRegions();
  std::scoped_lock lock(reg.mutex);
  auto& regions = reg.by_kernel[&ks];
  regions[base] = VirtualRegionRecord{.base = base, .size = size, .alloc_protect = alloc_protect};
}

void EraseVirtualRegion(const KernelState& ks, std::uint32_t base) {
  VirtualRegionRegistry& reg = GlobalVirtualRegions();
  std::scoped_lock lock(reg.mutex);
  if (auto it = reg.by_kernel.find(&ks); it != reg.by_kernel.end()) {
    it->second.erase(base);
  }
}

[[nodiscard]] std::optional<VirtualRegionRecord> LookupVirtualRegion(const KernelState& ks,
                                                                     std::uint32_t addr) {
  VirtualRegionRegistry& reg = GlobalVirtualRegions();
  std::scoped_lock lock(reg.mutex);
  const auto kit = reg.by_kernel.find(&ks);
  if (kit == reg.by_kernel.end() || kit->second.empty()) {
    return std::nullopt;
  }
  auto it = kit->second.upper_bound(addr);
  if (it == kit->second.begin()) {
    return std::nullopt;
  }
  --it;
  const VirtualRegionRecord& rec = it->second;
  if (addr >= rec.base &&
      static_cast<std::uint64_t>(addr) < static_cast<std::uint64_t>(rec.base) + rec.size) {
    return rec;
  }
  return std::nullopt;
}

[[nodiscard]] memory::PageAccess NtProtectToPageAccess(std::uint32_t protect) noexcept {
  const std::uint32_t base_prot = protect & 0xFFU;
  switch (base_prot) {
    case x_page_noaccess:
      return memory::PageAccess::kNoAccess;
    case x_page_readonly:
      return memory::PageAccess::kReadOnly;
    case x_page_readwrite:
    case x_page_writecopy:
      return memory::PageAccess::kReadWrite;
    case x_page_execute:
      return memory::PageAccess::kExecute;
    case x_page_execute_read:
      return memory::PageAccess::kExecuteRead;
    case x_page_execute_readwrite:
    case x_page_execute_writecopy:
      return memory::PageAccess::kExecuteReadWrite;
    default:
      return memory::PageAccess::kReadWrite;
  }
}

[[nodiscard]] std::uint32_t PageAccessToNtProtect(memory::PageAccess access) noexcept {
  switch (access) {
    case memory::PageAccess::kNoAccess:
      return x_page_noaccess;
    case memory::PageAccess::kReadOnly:
      return x_page_readonly;
    case memory::PageAccess::kWriteOnly:
    case memory::PageAccess::kReadWrite:
      return x_page_readwrite;
    case memory::PageAccess::kExecute:
      return x_page_execute;
    case memory::PageAccess::kExecuteRead:
      return x_page_execute_read;
    case memory::PageAccess::kExecuteReadWrite:
      return x_page_execute_readwrite;
  }
  return x_page_noaccess;
}

[[nodiscard]] std::uint32_t MmAllocatePhysicalMemoryExImpl(
    KernelState& ks, std::uint32_t /*flags*/, std::uint32_t region_size, std::uint32_t protect_bits,
    std::uint32_t min_addr, std::uint32_t max_addr, std::uint32_t alignment) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || region_size == 0U) {
    return 0U;
  }

  memory::PhysicalMirror mirror = memory::PhysicalMirror::kMirror4K;
  std::uint32_t mirror_page = memory::guest_page_size_4k;
  if ((protect_bits & x_mem_16mb_pages) != 0U) {
    mirror = memory::PhysicalMirror::kMirror16M;
    mirror_page = 16U * 1024U * 1024U;
  } else if ((protect_bits & x_mem_large_pages) != 0U || alignment >= memory::guest_page_size_64k) {
    mirror = memory::PhysicalMirror::kMirror64K;
    mirror_page = memory::guest_page_size_64k;
  }

  std::uint32_t effective_align = alignment;
  if (effective_align != 0U && !std::has_single_bit(effective_align)) {
    effective_align = std::bit_ceil(effective_align);
  }

  const memory::PageAccess access = NtProtectToPageAccess(protect_bits);
  memory::AllocationFlags alloc_flags{};
  alloc_flags.top_down = (protect_bits & x_mem_top_down) != 0U;
  alloc_flags.align_to_host_16k = true;
  alloc_flags.zero_initialize = (protect_bits & x_mem_nozero) == 0U;

  // Retail Xbox 360 reserves the low 64 KiB null physical page and top 4 MiB [0x1FC00000,
  // 0x20000000) for kernel/hypervisor/XAM; cap title physical allocations to [0x00010000,
  // 0x1FC00000) so title physical-memory binary probes (e.g. Halo 4) see authentic retail RAM
  // ceilings rather than mistaking 512 MiB for a 1 GiB devkit.
  constexpr std::uint32_t phys_title_floor = memory::guest_page_size_64k;
  constexpr std::uint32_t phys_title_limit_excl = 0x1FC00000U;
  if (region_size >= phys_title_limit_excl) {
    return 0U;
  }
  const std::uint64_t eff_max_excl = (max_addr == 0U || max_addr >= (phys_title_limit_excl - 1U))
                                         ? static_cast<std::uint64_t>(phys_title_limit_excl)
                                         : (static_cast<std::uint64_t>(max_addr) + 1ULL);
  const auto aligned_size = base::AlignUp<std::uint32_t>(region_size, mirror_page);
  if (aligned_size == 0U || aligned_size > (phys_title_limit_excl - phys_title_floor)) {
    return 0U;
  }

  if (min_addr > 0U || eff_max_excl < static_cast<std::uint64_t>(phys_title_limit_excl) ||
      (max_addr != 0U && max_addr != 0xFFFFFFFFU)) {
    const auto step =
        std::max<std::uint32_t>({effective_align, mirror_page, memory::host_page_size_16k});
    // In 0xE0000000 (kMirror4K), guest VA = 0xE0000000 + ((phys - 0x1000) & 0x1FFFFFFF), so
    // `cand` must sit at +0x1000 mod `step` for `cand_va` to honor `effective_align` and 16 KiB
    // host-page alignment simultaneously.
    const std::uint64_t phase_bytes =
        (mirror == memory::PhysicalMirror::kMirror4K) ? memory::guest_page_size_4k : 0ULL;
    const std::uint64_t min_floor = std::max<std::uint64_t>(min_addr, phys_title_floor);
    std::uint64_t range_lo =
        (min_floor <= phase_bytes)
            ? phase_bytes
            : (base::AlignUp<std::uint64_t>(min_floor - phase_bytes, step) + phase_bytes);
    if (range_lo + aligned_size > eff_max_excl) {
      return 0U;
    }
    const std::uint64_t max_base = eff_max_excl - aligned_size;
    if (max_base < range_lo) {
      return 0U;
    }
    const std::uint64_t range_hi = (((max_base - phase_bytes) / step) * step) + phase_bytes;
    if (range_hi < range_lo) {
      return 0U;
    }

    auto is_span_free = [&](std::uint32_t cand_phys, std::uint32_t* out_busy_off) -> bool {
      const std::uint32_t cand_va = memory::Memory::PhysicalToVirtualMirror(cand_phys, mirror);
      for (std::uint32_t off = 0U; off < aligned_size; off += memory::guest_page_size_4k) {
        if (mem->shadow_page_table().LoadAddress(cand_va + off).IsAllocated()) {
          if (out_busy_off != nullptr) {
            *out_busy_off = off;
          }
          return false;
        }
      }
      return true;
    };

    if (alloc_flags.top_down) {
      const auto lo_i64 = static_cast<std::int64_t>(range_lo);
      for (auto cand = static_cast<std::int64_t>(range_hi); cand >= lo_i64;) {
        std::uint32_t busy_off = 0U;
        if (is_span_free(static_cast<std::uint32_t>(cand), &busy_off)) {
          const std::uint32_t cand_va =
              memory::Memory::PhysicalToVirtualMirror(static_cast<std::uint32_t>(cand), mirror);
          if (mem->AllocateAt(cand_va, aligned_size, access)) {
            if (alloc_flags.zero_initialize) {
              mem->ZeroGuest(cand_va, aligned_size);
            }
            return cand_va;
          }
        }
        cand -= static_cast<std::int64_t>(step);
      }
    } else {
      for (std::uint64_t cand = range_lo; cand <= range_hi;) {
        std::uint32_t busy_off = 0U;
        if (is_span_free(static_cast<std::uint32_t>(cand), &busy_off)) {
          const std::uint32_t cand_va =
              memory::Memory::PhysicalToVirtualMirror(static_cast<std::uint32_t>(cand), mirror);
          if (mem->AllocateAt(cand_va, aligned_size, access)) {
            if (alloc_flags.zero_initialize) {
              mem->ZeroGuest(cand_va, aligned_size);
            }
            return cand_va;
          }
          cand += step;
        } else {
          const auto skip = base::AlignUp<std::uint64_t>(
              static_cast<std::uint64_t>(busy_off) + memory::guest_page_size_4k, step);
          cand += std::max<std::uint64_t>(step, skip);
        }
      }
    }
    return 0U;
  }

  return mem->AllocatePhysical(region_size, effective_align, access, mirror, alloc_flags);
}

[[nodiscard]] std::uint32_t ExAllocatePoolImpl(KernelState& ks, std::uint32_t size,
                                               std::uint32_t tag) {
  if (size == 0U) {
    return 0U;
  }
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return 0U;
  }

  constexpr std::uint32_t kernel_heap_threshold = 1024U * 1024U;
  std::uint32_t guest_addr = 0U;
  bool from_virtual = false;
  if (size <= kernel_heap_threshold) {
    guest_addr = ks.AllocateKernelMemory(size, 16U);
  }
  if (guest_addr == 0U) {
    guest_addr = mem->AllocateVirtual(size, memory::host_page_size_16k,
                                      memory::PageAccess::kReadWrite, /*use_64k_heap=*/false);
    from_virtual = (guest_addr != 0U);
  }
  if (guest_addr == 0U) {
    return 0U;
  }

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->memory_mutex);
  state->pool_allocs[guest_addr] = PoolAllocationRecord{
      .size = size,
      .tag = tag,
      .from_virtual_heap = from_virtual,
  };
  return guest_addr;
}

}  // namespace

void NtAllocateVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t region_size_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t alloc_type = ArgU32(ctx, 2U);
  const std::uint32_t protect_bits = ArgU32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || base_addr_ptr == 0U || region_size_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  auto base_addr = mem->Read<std::uint32_t>(base_addr_ptr);
  const auto region_size = mem->Read<std::uint32_t>(region_size_ptr);
  if (region_size == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const memory::PageAccess access = NtProtectToPageAccess(protect_bits);
  const bool use_64k = (alloc_type & (x_mem_large_pages | x_mem_16mb_pages)) != 0U;
  const std::uint32_t page_size =
      use_64k ? memory::guest_page_size_64k : memory::guest_page_size_4k;

  if ((alloc_type & x_mem_reset) != 0U && base_addr != 0U) {
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (base_addr != 0U) {
    memory::Heap* heap = mem->LookupHeap(base_addr);
    if (heap == nullptr) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    const std::uint32_t heap_page = heap->PageSize();
    const auto aligned_base = base::AlignDown<std::uint32_t>(base_addr, heap_page);
    const std::uint32_t end_offset = (base_addr - aligned_base) + region_size;
    const auto aligned_size = base::AlignUp<std::uint32_t>(end_offset, heap_page);

    // Inspect EVERY page across [aligned_base, aligned_base + aligned_size) so partial overlaps
    // are caught cleanly instead of only checking the first page.
    std::size_t allocated_pages = 0U;
    std::size_t total_pages = 0U;
    for (std::uint64_t p = aligned_base;
         p < static_cast<std::uint64_t>(aligned_base) + aligned_size;
         p += memory::guest_page_size_4k) {
      ++total_pages;
      if (mem->shadow_page_table().LoadAddress(static_cast<std::uint32_t>(p)).IsAllocated()) {
        ++allocated_pages;
      }
    }

    if (allocated_pages > 0U) {
      // Committing an already-reserved range requires ALL pages in range to be allocated and
      // MEM_COMMIT requested (and rejects pure MEM_RESERVE collisions or partial overlaps).
      if (allocated_pages == total_pages && (alloc_type & x_mem_commit) != 0U) {
        (void)mem->Protect(aligned_base, aligned_size, access);
        mem->Write<std::uint32_t>(base_addr_ptr, aligned_base);
        mem->Write<std::uint32_t>(region_size_ptr, aligned_size);
        ReturnStatus(ctx, x_status_success);
        return;
      }
      ReturnStatus(ctx, x_status_conflicting_addresses);
      return;
    }

    const bool reserve_only =
        (alloc_type & x_mem_commit) == 0U && (alloc_type & x_mem_reserve) != 0U;
    const memory::PageAccess initial_access = reserve_only ? memory::PageAccess::kNoAccess : access;
    if (!mem->AllocateAt(aligned_base, aligned_size, initial_access)) {
      ReturnStatus(ctx, x_status_no_memory);
      return;
    }

    const std::uint32_t actual_size = mem->QuerySize(aligned_base);
    RecordVirtualRegion(ks, aligned_base, actual_size, protect_bits);
    mem->Write<std::uint32_t>(base_addr_ptr, aligned_base);
    mem->Write<std::uint32_t>(region_size_ptr, actual_size);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  memory::AllocationFlags flags{};
  flags.top_down = (alloc_type & x_mem_top_down) != 0U;
  flags.align_to_host_16k = true;
  flags.zero_initialize = (alloc_type & x_mem_nozero) == 0U;

  const bool reserve_only = (alloc_type & x_mem_commit) == 0U && (alloc_type & x_mem_reserve) != 0U;
  const memory::PageAccess initial_access = reserve_only ? memory::PageAccess::kNoAccess : access;
  const auto aligned_size = base::AlignUp<std::uint32_t>(region_size, page_size);
  base_addr = mem->AllocateVirtual(aligned_size, page_size, initial_access, use_64k, flags);
  if (base_addr == 0U) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  const std::uint32_t actual_size = mem->QuerySize(base_addr);
  RecordVirtualRegion(ks, base_addr, actual_size, protect_bits);
  mem->Write<std::uint32_t>(base_addr_ptr, base_addr);
  mem->Write<std::uint32_t>(region_size_ptr, actual_size);
  ReturnStatus(ctx, x_status_success);
}

void NtFreeVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t region_size_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t free_type = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || base_addr_ptr == 0U || region_size_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto base_addr = mem->Read<std::uint32_t>(base_addr_ptr);
  const auto req_size = mem->Read<std::uint32_t>(region_size_ptr);
  if (base_addr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  if ((free_type & x_mem_release) != 0U) {
    std::uint32_t freed_size = 0U;
    if (!mem->Deallocate(base_addr, &freed_size)) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    EraseVirtualRegion(ks, base_addr);
    mem->Write<std::uint32_t>(region_size_ptr, freed_size);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if ((free_type & x_mem_decommit) != 0U) {
    const std::uint32_t alloc_size = mem->QuerySize(base_addr);
    if (alloc_size == 0U) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    const std::uint32_t decommit_size =
        (req_size == 0U) ? alloc_size : std::min(req_size, alloc_size);
    (void)mem->Protect(base_addr, decommit_size, memory::PageAccess::kNoAccess);
    mem->Write<std::uint32_t>(region_size_ptr, decommit_size);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  ReturnStatus(ctx, x_status_invalid_parameter);
}

void NtProtectVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t region_size_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t new_protect = ArgU32(ctx, 2U);
  const std::uint32_t old_protect_ptr = ArgGuestAddr(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || base_addr_ptr == 0U || region_size_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto base_addr = mem->Read<std::uint32_t>(base_addr_ptr);
  const auto region_size = mem->Read<std::uint32_t>(region_size_ptr);
  if (base_addr == 0U || region_size == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  memory::PageAccess old_access = memory::PageAccess::kNoAccess;
  if (!mem->Protect(base_addr, region_size, NtProtectToPageAccess(new_protect), &old_access)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  if (old_protect_ptr != 0U) {
    mem->Write<std::uint32_t>(old_protect_ptr, PageAccessToNtProtect(old_access));
  }
  ReturnStatus(ctx, x_status_success);
}

void NtQueryVirtualMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t info_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const memory::Heap* heap = mem->LookupHeap(base_addr);
  const std::uint32_t page_size = (heap != nullptr) ? heap->PageSize() : memory::guest_page_size_4k;
  const auto aligned_addr = base::AlignDown<std::uint32_t>(base_addr, page_size);
  const std::uint32_t alloc_size = mem->QuerySize(base_addr);
  const memory::ShadowPageEntry shadow = mem->shadow_page_table().LoadAddress(aligned_addr);

  GuestMemoryBasicInfo info{};
  info.base_address = aligned_addr;
  const std::optional<VirtualRegionRecord> tracked = LookupVirtualRegion(ks, aligned_addr);
  if ((alloc_size > 0U || tracked.has_value()) && shadow.IsAllocated()) {
    const std::uint32_t prot = PageAccessToNtProtect(shadow.Access());
    if (tracked.has_value() && mem->QuerySize(tracked->base) > 0U) {
      info.allocation_base = tracked->base;
      info.allocation_protect = tracked->alloc_protect;
      info.region_size = (tracked->base + tracked->size) - aligned_addr;
    } else {
      info.allocation_base = aligned_addr;
      info.allocation_protect = prot;
      info.region_size = (alloc_size > 0U) ? alloc_size : page_size;
    }
    info.state = (shadow.Access() == memory::PageAccess::kNoAccess) ? x_mem_reserve : x_mem_commit;
    info.protect = prot;
    info.type = x_mem_private;
  } else {
    info.allocation_base = 0U;
    info.allocation_protect = 0U;
    info.region_size = page_size;
    info.state = x_mem_free;
    info.protect = x_page_noaccess;
    info.type = 0U;
  }

  mem->CopyToGuest(info_ptr, &info, sizeof(info));
  ReturnStatus(ctx, x_status_success);
}

void MmAllocatePhysicalMemoryEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t flags = ArgU32(ctx, 0U);
  const std::uint32_t region_size = ArgU32(ctx, 1U);
  const std::uint32_t protect_bits = ArgU32(ctx, 2U);
  const std::uint32_t min_addr = ArgU32(ctx, 3U);
  const std::uint32_t max_addr = ArgU32(ctx, 4U);
  const std::uint32_t alignment = ArgU32(ctx, 5U);

  ReturnU32(ctx, MmAllocatePhysicalMemoryExImpl(ks, flags, region_size, protect_bits, min_addr,
                                                max_addr, alignment));
}

void MmAllocatePhysicalMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t flags = ArgU32(ctx, 0U);
  const std::uint32_t region_size = ArgU32(ctx, 1U);
  const std::uint32_t protect_bits = ArgU32(ctx, 2U);

  ReturnU32(ctx, MmAllocatePhysicalMemoryExImpl(ks, flags, region_size, protect_bits, 0U,
                                                0xFFFFFFFFU, 0U));
}

void MmFreePhysicalMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized() && base_addr != 0U) {
    (void)mem->Deallocate(base_addr);
  }
  ReturnU32(ctx, 0U);
}

void MmGetPhysicalAddress(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  if (base_addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  if (memory::Memory::IsPhysicalMirrorAddress(base_addr)) {
    ReturnU32(ctx, memory::Memory::PhysicalMirrorToPhysical(base_addr));
    return;
  }
  // Non-physical virtual allocations (< 0xA0000000) have no Xbox 360 physical mirror address.
  ReturnU32(ctx, 0U);
}

void MmIsAddressValid(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t guest_addr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || guest_addr == 0U) {
    ReturnBool(ctx, false);
    return;
  }
  const bool valid = mem->shadow_page_table().LoadAddress(guest_addr).IsAllocated() ||
                     mem->mmio_registry().MaybeMmioAddress(guest_addr);
  ReturnBool(ctx, valid);
}

void MmQueryAddressProtect(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || base_addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  ReturnU32(ctx, PageAccessToNtProtect(mem->QueryProtect(base_addr)));
}

void MmSetAddressProtect(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t region_size = ArgU32(ctx, 1U);
  const std::uint32_t protect_bits = ArgU32(ctx, 2U);
  if (mem != nullptr && mem->IsInitialized() && base_addr != 0U && region_size != 0U) {
    (void)mem->Protect(base_addr, region_size, NtProtectToPageAccess(protect_bits));
  }
  ReturnU32(ctx, 0U);
}

void MmQueryAllocationSize(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || base_addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  ReturnU32(ctx, mem->QuerySize(base_addr));
}

void MmQueryStatistics(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t stats_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || stats_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto input_len = mem->Read<std::uint32_t>(stats_ptr);
  if (input_len != sizeof(GuestMmStatistics)) {
    ReturnStatus(ctx, x_status_info_length_mismatch);
    return;
  }

  const std::uint32_t total_phys_pages = mem->physical_heap().TotalPageCount();
  const std::uint32_t used_phys_pages = mem->physical_heap().AllocatedPageCount();
  const auto kernel_pages = static_cast<std::uint32_t>(
      (ks.kernel_heap().PoolSize() + memory::guest_page_size_4k - 1U) / memory::guest_page_size_4k);
  const std::uint32_t v4k_pages = mem->virtual_heap_4k().AllocatedPageCount();
  const std::uint32_t v64k_pages = mem->virtual_heap_64k().AllocatedPageCount() *
                                   (memory::guest_page_size_64k / memory::guest_page_size_4k);
  const std::uint32_t title_image_pages = mem->title_heap().AllocatedPageCount();
  const std::uint32_t used_total = used_phys_pages + kernel_pages;
  const std::uint32_t avail_pages =
      (total_phys_pages > used_total) ? (total_phys_pages - used_total) : 0U;

  GuestMmStatistics stats{};
  stats.length = static_cast<std::uint32_t>(sizeof(GuestMmStatistics));
  stats.total_physical_pages = total_phys_pages;
  stats.kernel_pages = kernel_pages;
  stats.title_available_pages = avail_pages;
  stats.title_total_virtual_memory_bytes =
      mem->virtual_heap_4k().HeapSize() + mem->virtual_heap_64k().HeapSize();
  stats.title_reserved_virtual_memory_bytes = (v4k_pages + v64k_pages) * memory::guest_page_size_4k;
  stats.title_physical_pages = used_phys_pages;
  stats.title_pool_pages =
      static_cast<std::uint32_t>((ks.kernel_heap().UsedBytes() + memory::guest_page_size_4k - 1U) /
                                 memory::guest_page_size_4k);
  stats.title_stack_pages = static_cast<std::uint32_t>(ks.RegisteredThreadCount() * 16U);
  stats.title_image_pages = title_image_pages;
  stats.title_heap_pages = v4k_pages;
  stats.title_virtual_pages = v4k_pages + v64k_pages;
  stats.title_page_table_pages = 256U;
  stats.title_cache_pages = 0U;
  stats.system_available_pages = 0U;
  stats.system_total_virtual_memory_bytes = 0U;
  stats.system_reserved_virtual_memory_bytes = 0U;
  stats.system_physical_pages = kernel_pages;
  stats.system_pool_pages = kernel_pages;
  stats.system_stack_pages = 0U;
  stats.system_image_pages = 0U;
  stats.system_heap_pages = 0U;
  stats.system_virtual_pages = 0U;
  stats.system_page_table_pages = 0U;
  stats.system_cache_pages = 0U;
  stats.highest_physical_page = total_phys_pages - 1U;

  mem->CopyToGuest(stats_ptr, &stats, sizeof(stats));
  ReturnStatus(ctx, x_status_success);
}

void NtAllocateEncryptedMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t region_size = ArgU32(ctx, 1U);
  const std::uint32_t base_addr_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || region_size == 0U || base_addr_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto aligned_size = base::AlignUp<std::uint32_t>(region_size, memory::guest_page_size_64k);
  const std::uint32_t addr = mem->AllocateVirtual(aligned_size, memory::guest_page_size_64k,
                                                  memory::PageAccess::kReadWrite, true);
  if (addr == 0U) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->memory_mutex);
    state->encrypted_allocs[addr] = aligned_size;
  }

  mem->Write<std::uint32_t>(base_addr_ptr, addr);
  ReturnStatus(ctx, x_status_success);
}

void NtFreeEncryptedMemory(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t arg1 = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || arg1 == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::uint32_t addr_to_free = 0U;
  bool write_zero_ptr = false;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->memory_mutex);
    if (const auto direct_it = state->encrypted_allocs.find(arg1);
        direct_it != state->encrypted_allocs.end()) {
      addr_to_free = arg1;
      state->encrypted_allocs.erase(direct_it);
    } else {
      const auto indirect = mem->Read<std::uint32_t>(arg1);
      if (const auto ind_it = state->encrypted_allocs.find(indirect);
          ind_it != state->encrypted_allocs.end()) {
        addr_to_free = indirect;
        write_zero_ptr = true;
        state->encrypted_allocs.erase(ind_it);
      }
    }
  }

  if (addr_to_free == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  (void)mem->Deallocate(addr_to_free);
  if (write_zero_ptr) {
    mem->Write<std::uint32_t>(arg1, 0U);
  }
  ReturnStatus(ctx, x_status_success);
}

void ExAllocatePoolTypeWithTag(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t size = ArgU32(ctx, 0U);
  const std::uint32_t tag = ArgU32(ctx, 1U);
  ReturnU32(ctx, ExAllocatePoolImpl(ks, size, tag));
}

void ExAllocatePoolWithTag(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t size = ArgU32(ctx, 0U);
  const std::uint32_t tag = ArgU32(ctx, 1U);
  ReturnU32(ctx, ExAllocatePoolImpl(ks, size, tag));
}

void ExAllocatePool(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t size = ArgU32(ctx, 0U);
  ReturnU32(ctx, ExAllocatePoolImpl(ks, size, 0U));
}

void ExFreePool(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  if (base_addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  bool from_virtual = false;
  bool found = false;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->memory_mutex);
    if (const auto it = state->pool_allocs.find(base_addr); it != state->pool_allocs.end()) {
      from_virtual = it->second.from_virtual_heap;
      found = true;
      state->pool_allocs.erase(it);
    }
  }

  if (found) {
    if (from_virtual) {
      if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
        (void)mem->Deallocate(base_addr);
      }
    } else {
      ks.FreeKernelMemory(base_addr);
    }
  } else {
    ks.FreeKernelMemory(base_addr);
  }
  ReturnU32(ctx, 0U);
}

void ExQueryPoolBlockSize(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 0U);
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->memory_mutex);
  if (const auto it = state->pool_allocs.find(base_addr); it != state->pool_allocs.end()) {
    ReturnU32(ctx, it->second.size);
    return;
  }
  ReturnU32(ctx, 0U);
}

void MmMapIoSpace(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t phys_addr = ArgU32(ctx, 0U);
  if (phys_addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  // Hardware MMIO range [0x7F000000, 0x7FFFFFFF] maps directly at its guest MMIO address.
  if (phys_addr >= memory::mmio_region_base && phys_addr < 0x80000000U) {
    ReturnU32(ctx, phys_addr);
    return;
  }
  // Physical RAM maps cleanly into the 64 KiB physical mirror (0xA0000000+).
  ReturnU32(ctx,
            memory::Memory::PhysicalToVirtualMirror(phys_addr, memory::PhysicalMirror::kMirror64K));
}

void MmUnmapIoSpace(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void MmCreateKernelStack(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t req_size = ArgU32(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized()) {
    ReturnU32(ctx, 0U);
    return;
  }
  const std::uint32_t raw_size = req_size != 0U ? req_size : 0x10000U;
  const std::uint32_t alloc_size = (raw_size + 0xFFFU) & ~0xFFFU;
  const std::uint32_t base =
      mem->AllocateVirtual(alloc_size, 0x1000U, memory::PageAccess::kReadWrite, false);
  if (base == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  // Kernel stacks grow downward; Xbox 360 returns the high stack-top pointer.
  ReturnU32(ctx, base + alloc_size);
}

void MmDeleteKernelStack(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t stack_base = ArgGuestAddr(ctx, 0U);
  const std::uint32_t stack_limit = ArgGuestAddr(ctx, 1U);
  if (mem != nullptr && mem->IsInitialized()) {
    const std::uint32_t target = (stack_limit != 0U) ? stack_limit : stack_base;
    if (target != 0U) {
      (void)mem->Deallocate(target);
    }
  }
  ReturnStatus(ctx, x_status_success);
}

}  // namespace xello::kernel::xboxkrnl
