// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/heap.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <mach/mach_init.h>
#include <mach/mach_vm.h>
#include <map>
#include <mutex>
#include <ranges>
#include <unordered_map>

namespace xello::kernel::xboxkrnl {

namespace {

[[nodiscard]] bool IsMemReadable(const memory::Memory* mem, std::uint32_t addr,
                                 std::size_t size) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end_excl =
      static_cast<std::uint64_t>(addr) + static_cast<std::uint64_t>(size);
  if (end_excl > 0x100000000ULL) {
    return false;
  }
  const auto end_incl = static_cast<std::uint32_t>(end_excl - 1ULL);
  for (std::uint32_t page = addr & ~(memory::guest_page_size_4k - 1U);;
       page += memory::guest_page_size_4k) {
    const auto entry = mem->shadow_page_table().LoadAddress(page);
    if (!entry.IsAllocated() || !entry.IsReadable()) {
      return false;
    }
    if (page >= (end_incl & ~(memory::guest_page_size_4k - 1U))) {
      break;
    }
  }
  return true;
}

[[nodiscard]] bool IsMemWritable(const memory::Memory* mem, std::uint32_t addr,
                                 std::size_t size) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end_excl =
      static_cast<std::uint64_t>(addr) + static_cast<std::uint64_t>(size);
  if (end_excl > 0x100000000ULL) {
    return false;
  }
  const auto end_incl = static_cast<std::uint32_t>(end_excl - 1ULL);
  for (std::uint32_t page = addr & ~(memory::guest_page_size_4k - 1U);;
       page += memory::guest_page_size_4k) {
    const auto entry = mem->shadow_page_table().LoadAddress(page);
    if (!entry.IsAllocated() || !entry.IsWritable()) {
      return false;
    }
    if (page >= (end_incl & ~(memory::guest_page_size_4k - 1U))) {
      break;
    }
  }
  return true;
}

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
  const std::uint32_t region_type = ArgU32(ctx, 0U);
  const std::uint32_t region_size = ArgU32(ctx, 1U);
  const std::uint32_t base_addr_ptr = ArgGuestAddr(ctx, 2U);

  constexpr std::uint32_t k_max_encrypted_alloc_bytes = 256U * 1024U * 1024U;
  if (mem == nullptr || !mem->IsInitialized() || region_size == 0U ||
      region_size > k_max_encrypted_alloc_bytes || base_addr_ptr == 0U ||
      !IsMemWritable(mem, base_addr_ptr, sizeof(std::uint32_t))) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto aligned_size = base::AlignUp<std::uint32_t>(region_size, memory::guest_page_size_64k);
  if (aligned_size == 0U || aligned_size > k_max_encrypted_alloc_bytes) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::uint32_t addr = mem->AllocateVirtual(aligned_size, memory::guest_page_size_64k,
                                                  memory::PageAccess::kReadWrite, true);
  if (addr == 0U) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  // Always zero-initialize encrypted memory backing before exposing to guest.
  mem->ZeroGuest(addr, aligned_size);

  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->memory_mutex);
    state->encrypted_allocs[addr] = EncryptedAllocRecord{
        .size = aligned_size,
        .region_type = region_type,
    };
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
  std::uint32_t size_to_wipe = 0U;
  bool write_zero_ptr = false;
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->memory_mutex);
    if (const auto direct_it = state->encrypted_allocs.find(arg1);
        direct_it != state->encrypted_allocs.end()) {
      addr_to_free = arg1;
      size_to_wipe = direct_it->second.size;
      state->encrypted_allocs.erase(direct_it);
    } else if (IsMemReadable(mem, arg1, sizeof(std::uint32_t))) {
      const auto indirect = mem->Read<std::uint32_t>(arg1);
      if (const auto ind_it = state->encrypted_allocs.find(indirect);
          ind_it != state->encrypted_allocs.end()) {
        addr_to_free = indirect;
        size_to_wipe = ind_it->second.size;
        write_zero_ptr = IsMemWritable(mem, arg1, sizeof(std::uint32_t));
        state->encrypted_allocs.erase(ind_it);
      }
    }
  }

  if (addr_to_free == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  if (size_to_wipe > 0U && IsMemWritable(mem, addr_to_free, size_to_wipe)) {
    mem->ZeroGuest(addr_to_free, size_to_wipe);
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

// Ordinal 0x00C2 (194): PVOID MmMapIoSpace(ULONG type, ULONG physical_address, SIZE_T num_bytes,
//                                          ULONG protect)
// Retail Xbox 360 ABI passes the 32-bit physical address in r4 (with r3 carrying the address-space
// selector, e.g. `2` for uncached/XMA context I/O mappings, r5=size, r6=PAGE_READWRITE|NOCACHE).
void MmMapIoSpace(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t phys_addr = ArgU32(ctx, 1U);
  if (phys_addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  // Hardware MMIO range [0x7F000000, 0x7FFFFFFF] maps directly at its guest MMIO address.
  if (phys_addr >= memory::mmio_region_base && phys_addr < 0x80000000U) {
    ReturnU32(ctx, phys_addr);
    return;
  }
  // Already-mirrored physical addresses return directly.
  if (memory::Memory::IsPhysicalMirrorAddress(phys_addr)) {
    ReturnU32(ctx, phys_addr);
    return;
  }
  // Physical RAM (< 512 MiB) maps cleanly into the 64 KiB physical mirror (0xA0000000+).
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

// Ordinal 0x02A4 (676): ULONG KeGetImagePageTableEntry(PVOID address)
// Returns PPC64 HPTE protection bits for a loaded XEX2 image page (used by XNA `RuntimeHost.xex`
// to map `NetCFUserMode.dll` sections into its user-mode page table):
//   bit 2 (0x4): N (No-Execute)
//   bits [1:0] : PP (0b10 = ReadWrite, 0b11 = ReadOnly / ExecuteRead)
void KeGetImagePageTableEntry(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t addr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || addr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Union permissions across the containing 64 KiB XEX2 page (matching Xbox 360 64 KiB image
  // page granularity so mixed `.xedata`+`.text` 64 KiB pages report executable).
  const std::uint32_t page64_base = addr & ~0xFFFFU;
  memory::PageAccess combined = memory::PageAccess::kNoAccess;
  bool any_allocated = false;
  for (std::uint32_t off = 0U; off < 0x10000U; off += memory::guest_page_size_4k) {
    const memory::ShadowPageEntry shadow = mem->shadow_page_table().LoadAddress(page64_base + off);
    if (shadow.IsAllocated() && shadow.Access() != memory::PageAccess::kNoAccess) {
      any_allocated = true;
      combined = memory::CombinePageAccess(combined, shadow.Access());
    }
  }
  if (!any_allocated) {
    ReturnU32(ctx, 0U);
    return;
  }

  std::uint32_t pte_low = 0x7U;  // PP=0b11, N=1 (Read-Only, NX)
  if (memory::HasExecuteAccess(combined)) {
    pte_low = 0x3U;  // PP=0b11, N=0 (Execute-Read)
  } else if (memory::HasWriteAccess(combined)) {
    pte_low = 0x6U;  // PP=0b10, N=1 (Read-Write, NX)
  }
  const std::uint32_t pfn_bits =
      memory::Memory::IsPhysicalMirrorAddress(page64_base)
          ? (memory::Memory::PhysicalMirrorToPhysical(page64_base) & ~0xFFFU)
          : (page64_base & 0x1FFFF000U);
  ReturnU32(ctx, pfn_bits | pte_low);
}

namespace {

// Canonical Xbox 360 PPC64 CONTEXT (0xA40 bytes) & KTRAP_FRAME (0x1C0 bytes) offsets.
inline constexpr std::uint32_t k_ctx_flags_off = 0x000U;
inline constexpr std::uint32_t k_ctx_msr_off = 0x004U;
inline constexpr std::uint32_t k_ctx_iar_off = 0x008U;
inline constexpr std::uint32_t k_ctx_lr_off = 0x00CU;
inline constexpr std::uint32_t k_ctx_ctr_off = 0x010U;
inline constexpr std::uint32_t k_ctx_gpr_base_off = 0x018U;
inline constexpr std::uint32_t k_ctx_cr_off = 0x118U;
inline constexpr std::uint32_t k_ctx_xer_off = 0x11CU;
inline constexpr std::uint32_t k_ctx_fpscr_off = 0x120U;
inline constexpr std::uint32_t k_ctx_fpr_base_off = 0x128U;
inline constexpr std::uint32_t k_ctx_fpr_block_size = 8U + (cpu::ppc::num_fprs * 8U);
inline constexpr std::uint32_t k_ctx_vscr_off = 0x230U;
inline constexpr std::uint32_t k_ctx_vr_base_off = 0x240U;
inline constexpr std::uint32_t k_ctx_vr_block_size = 16U + (cpu::ppc::num_vrs * 16U);
inline constexpr std::uint32_t k_ctx_min_size = 0x128U;

inline constexpr std::uint32_t k_ctx_flag_control = 0x00000001U;
inline constexpr std::uint32_t k_ctx_flag_floating_point = 0x00000002U;
inline constexpr std::uint32_t k_ctx_flag_integer = 0x00000004U;
inline constexpr std::uint32_t k_ctx_flag_vector = 0x00000020U;
inline constexpr std::size_t k_max_user_mode_fpu_snapshots = 8U;

inline constexpr std::uint32_t k_trap_frame_size = 0x1C0U;
inline constexpr std::uint32_t k_trap_gpr_base_off = 0x050U;
inline constexpr std::uint32_t k_trap_ctr_off = 0x198U;
inline constexpr std::uint32_t k_trap_cr_off = 0x1A0U;
inline constexpr std::uint32_t k_trap_xer_off = 0x1A4U;
inline constexpr std::uint32_t k_trap_lr_off = 0x1A8U;
inline constexpr std::uint32_t k_trap_iar_off = 0x1ACU;
inline constexpr std::uint32_t k_trap_msr_off = 0x1B0U;

inline constexpr std::uint32_t k_ppc_sc_opcode = 0x44000002U;
inline constexpr std::uint32_t k_ppc_lis_r0_neg1 = 0x3C00FFFFU;
inline constexpr std::uint64_t k_user_mode_callback_sentinel_lr = 0xDEADBEE0ULL;

struct SavedPpcRegisters {
  std::array<std::uint64_t, cpu::ppc::num_gprs> r{};
  std::uint64_t lr = 0U;
  std::uint64_t ctr = 0U;
  std::array<std::uint32_t, cpu::ppc::num_cr_fields> cr_fields{};
  std::uint8_t xer_so = 0U;
  std::uint8_t xer_ov = 0U;
  std::uint8_t xer_ca = 0U;
  std::uint8_t xer_byte_count = 0U;
  std::uint32_t msr = 0U;
  std::uint32_t fpscr = 0U;
  std::uint32_t vscr = 0U;
  std::uint64_t host_return_lr = 0U;
  std::uint32_t dynamic_blr_target_pc = 0U;
  std::array<double, cpu::ppc::num_fprs> f{};
  std::array<cpu::ppc::Vec128, cpu::ppc::num_vrs> v{};
};

void SavePpcRegisters(const cpu::ppc::PPCContext& ctx, SavedPpcRegisters* out) noexcept {
  std::memcpy(out->r.data(), ctx.r, sizeof(ctx.r));
  out->lr = ctx.lr;
  out->ctr = ctx.ctr;
  std::memcpy(out->cr_fields.data(), ctx.cr_fields, sizeof(ctx.cr_fields));
  out->xer_so = ctx.xer_so;
  out->xer_ov = ctx.xer_ov;
  out->xer_ca = ctx.xer_ca;
  out->xer_byte_count = ctx.xer_byte_count;
  out->msr = ctx.msr;
  out->fpscr = ctx.fpscr;
  out->vscr = ctx.vscr;
  out->host_return_lr = ctx.host_return_lr;
  out->dynamic_blr_target_pc = ctx.dynamic_blr_target_pc;
  std::memcpy(out->f.data(), ctx.f, sizeof(ctx.f));
  std::memcpy(out->v.data(), ctx.v, sizeof(ctx.v));
}

void RestorePpcRegisters(const SavedPpcRegisters& saved, cpu::ppc::PPCContext* ctx) noexcept {
  std::memcpy(ctx->r, saved.r.data(), sizeof(ctx->r));
  ctx->lr = saved.lr;
  ctx->ctr = saved.ctr;
  std::memcpy(ctx->cr_fields, saved.cr_fields.data(), sizeof(ctx->cr_fields));
  ctx->xer_so = saved.xer_so;
  ctx->xer_ov = saved.xer_ov;
  ctx->xer_ca = saved.xer_ca;
  ctx->xer_byte_count = saved.xer_byte_count;
  ctx->msr = saved.msr;
  ctx->fpscr = saved.fpscr;
  ctx->vscr = saved.vscr;
  ctx->host_return_lr = saved.host_return_lr;
  ctx->dynamic_blr_target_pc = saved.dynamic_blr_target_pc;
  std::memcpy(ctx->f, saved.f.data(), sizeof(ctx->f));
  std::memcpy(ctx->v, saved.v.data(), sizeof(ctx->v));
}

// Restores KernelMode's GPR/control frame on KeLeaveUserMode exit while leaving the live
// hardware floating-point (`f0..f31`, `fpscr`) and vector (`v0..v127`, `vscr`) register files
// untouched, matching Xbox 360 hardware (`HvEnterUserMode` / `KeLeaveUserMode` do not save or
// clobber FPRs/VRs):
//  - Volatile `f1..f13`/`v2..v13` carry UserMode syscall arguments into KernelMode and return
//    float/vector results back across `KeEnterUserMode(flags=CONTEXT_CONTROL|CONTEXT_INTEGER)`.
//  - Callee-saved `f14..f31`/`v14..v31`/`v64..v127` remain live across `sc` -> `KeLeaveUserMode`
//    -> KernelMode C++ syscall handler (PPC64 ABI) -> `KeContextFromKframes(flags=5)` ->
//    `KeEnterUserMode(flags=5)` (e.g. XNA `RuntimeHost.xex`), where neither `KTRAP_FRAME` nor
//    `CONTEXT` carries FPR/VR state.
void RestoreKernelRegistersOnLeaveUserMode(const SavedPpcRegisters& saved_kernel,
                                           cpu::ppc::PPCContext* ctx) noexcept {
  std::memcpy(ctx->r, saved_kernel.r.data(), sizeof(ctx->r));
  ctx->lr = saved_kernel.lr;
  ctx->ctr = saved_kernel.ctr;
  std::memcpy(ctx->cr_fields, saved_kernel.cr_fields.data(), sizeof(ctx->cr_fields));
  ctx->xer_so = saved_kernel.xer_so;
  ctx->xer_ov = saved_kernel.xer_ov;
  ctx->xer_ca = saved_kernel.xer_ca;
  ctx->xer_byte_count = saved_kernel.xer_byte_count;
  ctx->msr = saved_kernel.msr;
  ctx->host_return_lr = saved_kernel.host_return_lr;
  ctx->dynamic_blr_target_pc = saved_kernel.dynamic_blr_target_pc;
}

void RecordUserModeFpuSnapshot(KernelState& ks, std::uint32_t thread_id, std::uint32_t trap_iar,
                               std::uint32_t trap_sp, const SavedPpcRegisters& saved_user) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->memory_mutex);
  auto& history = state->user_mode_fpu_snapshots[thread_id];
  std::erase_if(history, [trap_iar, trap_sp](const UserModeFpuSnapshot& s) noexcept {
    return s.trap_iar == trap_iar && s.trap_sp == trap_sp;
  });
  UserModeFpuSnapshot snap{};
  snap.trap_iar = trap_iar;
  snap.trap_sp = trap_sp;
  snap.fpscr = saved_user.fpscr;
  snap.vscr = saved_user.vscr;
  snap.f = saved_user.f;
  snap.v = saved_user.v;
  history.push_back(snap);
  while (history.size() > k_max_user_mode_fpu_snapshots) {
    history.pop_front();
  }
}

[[nodiscard]] bool LookupUserModeFpuSnapshot(KernelState& ks, std::uint32_t thread_id,
                                             std::uint32_t trap_iar, std::uint32_t trap_sp,
                                             UserModeFpuSnapshot* out_snap) {
  if (out_snap == nullptr) {
    return false;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->memory_mutex);
  const auto it = state->user_mode_fpu_snapshots.find(thread_id);
  if (it == state->user_mode_fpu_snapshots.end() || it->second.empty()) {
    return false;
  }
  const auto& history = it->second;
  // 1. Exact (Iar, Sp) match (distinguishes outer trap frame across nested KeEnterUserMode calls).
  for (const auto& entry : std::views::reverse(history)) {
    if (entry.trap_iar == trap_iar && entry.trap_sp == trap_sp) {
      *out_snap = entry;
      return true;
    }
  }
  // 2. Stack-pointer match (covers cases where TrapHandler adjusted Iar before
  // KeContextFromKframes).
  if (trap_sp != 0U) {
    for (const auto& entry : std::views::reverse(history)) {
      if (entry.trap_sp == trap_sp) {
        *out_snap = entry;
        return true;
      }
    }
  }
  // 3. Fallback to most recent UserMode trap snapshot on this thread.
  *out_snap = history.back();
  return true;
}

[[nodiscard]] std::uint32_t DecodeBranchTarget(std::uint32_t pc, std::uint32_t insn) noexcept {
  std::uint32_t li = insn & 0x03FFFFFCU;
  if ((li & 0x02000000U) != 0U) {
    li |= 0xFC000000U;
  }
  return ((insn & 0x2U) != 0U) ? li : (pc + li);
}

[[nodiscard]] std::uint32_t FindInlineScReturnPc(const memory::Memory& mem, std::uint32_t start_va,
                                                 std::uint32_t max_bytes,
                                                 std::uint16_t syscall_id) noexcept {
  if (start_va == 0U || (start_va & 3U) != 0U || max_bytes < 4U) {
    return 0U;
  }
  const std::uint32_t expected_lis_r0 = 0x3C000000U | static_cast<std::uint32_t>(syscall_id);
  std::uint32_t first_sc_before_blr = 0U;
  bool seen_blr = false;
  for (std::uint32_t off = 0U; off < max_bytes; off += 4U) {
    const std::uint32_t pc = start_va + off;
    if (!IsMemReadable(&mem, pc, 4U)) {
      break;
    }
    const auto insn = mem.Read<std::uint32_t>(pc);
    if (insn == k_ppc_sc_opcode) {
      if (!seen_blr && first_sc_before_blr == 0U) {
        first_sc_before_blr = pc + 4U;
      }
      // Check preceding 1..6 instructions for `lis r0, <syscall_id>`.
      for (std::uint32_t back = 4U; back <= 24U; back += 4U) {
        if (pc >= back && IsMemReadable(&mem, pc - back, 4U) &&
            mem.Read<std::uint32_t>(pc - back) == expected_lis_r0) {
          return pc + 4U;
        }
      }
    } else if (insn == 0x4E800020U) {  // `blr`
      seen_blr = true;
    }
  }
  return first_sc_before_blr;
}

[[nodiscard]] std::uint32_t FindScReturnPcInThunk(const memory::Memory& mem, std::uint32_t thunk_va,
                                                  std::uint16_t syscall_id) noexcept {
  if ((thunk_va & 3U) != 0U || !IsMemReadable(&mem, thunk_va, 8U)) {
    return 0U;
  }
  if (const std::uint32_t ret_pc = FindInlineScReturnPc(mem, thunk_va, 0x200U, syscall_id);
      ret_pc != 0U) {
    return ret_pc;
  }
  // Follow a single unconditional tail-branch wrapper (`b <thunk>`).
  const auto first = mem.Read<std::uint32_t>(thunk_va);
  if ((first >> 26U) == 18U && (first & 1U) == 0U) {
    const std::uint32_t target = DecodeBranchTarget(thunk_va, first);
    if ((target & 3U) == 0U && IsMemReadable(&mem, target, 8U)) {
      return FindInlineScReturnPc(mem, target, 0x200U, syscall_id);
    }
  }
  return 0U;
}

[[nodiscard]] std::uint32_t ResolveUserModeScReturnPc(KernelState& ks,
                                                      const cpu::ppc::PPCContext& ctx,
                                                      std::uint32_t current_user_pc) {
  const memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return 0U;
  }

  const auto syscall_id = static_cast<std::uint16_t>((ctx.r[0] >> 16U) & 0xFFFFU);

  // 1. Return / exception exit stub entered via `blr`: `lis r0, -1; sc; lis r0, -1` at `ctx.lr`.
  const auto lr32 = static_cast<std::uint32_t>(ctx.lr);
  if ((lr32 & 3U) == 0U && IsMemReadable(mem, lr32, 8U) &&
      mem->Read<std::uint32_t>(lr32) == k_ppc_lis_r0_neg1 &&
      mem->Read<std::uint32_t>(lr32 + 4U) == k_ppc_sc_opcode) {
    return lr32 + 8U;
  }

  // 2. Direct `bl <thunk>` (or 1-hop tail-branch wrapper) at `ctx.lr - 4`.
  if (lr32 >= 4U && (lr32 & 3U) == 0U && IsMemReadable(mem, lr32 - 4U, 4U)) {
    const auto call_insn = mem->Read<std::uint32_t>(lr32 - 4U);
    if ((call_insn >> 26U) == 18U && (call_insn & 1U) != 0U) {
      const std::uint32_t target = DecodeBranchTarget(lr32 - 4U, call_insn);
      if (const std::uint32_t ret_pc = FindScReturnPcInThunk(*mem, target, syscall_id);
          ret_pc != 0U) {
        return ret_pc;
      }
    }
  }

  // 3. Indirect `bctrl` via CTR.
  const auto ctr32 = static_cast<std::uint32_t>(ctx.ctr);
  if (const std::uint32_t ret_pc = FindScReturnPcInThunk(*mem, ctr32, syscall_id); ret_pc != 0U) {
    return ret_pc;
  }

  // 3b. Inline `lis r0, <id>; sc` emitted inside dynamic / JIT UserMode code (e.g. .NET CF JIT
  //     managed-to-native stubs where `lr` still points after the preceding `bl`/`bctrl`).
  if (current_user_pc != 0U && current_user_pc >= lr32 && (current_user_pc - lr32) < 0x1000U) {
    if (const std::uint32_t ret_pc =
            FindInlineScReturnPc(*mem, current_user_pc, 0x200U, syscall_id);
        ret_pc != 0U) {
      return ret_pc;
    }
    if (const std::uint32_t ret_pc =
            FindInlineScReturnPc(*mem, lr32, (current_user_pc - lr32) + 4U, syscall_id);
        ret_pc != 0U) {
      return ret_pc;
    }
  } else {
    if (const std::uint32_t ret_pc = FindInlineScReturnPc(*mem, lr32, 0x200U, syscall_id);
        ret_pc != 0U) {
      return ret_pc;
    }
    if (current_user_pc != 0U) {
      if (const std::uint32_t ret_pc =
              FindInlineScReturnPc(*mem, current_user_pc, 0x200U, syscall_id);
          ret_pc != 0U) {
        return ret_pc;
      }
    }
  }

  // 4. Cached scan of loaded XEX2 modules for `lis r0, <syscall_id>; sc` (covers arbitrary
  // multi-hop tail-calls / function-pointer jumps into UserMode syscall thunks).
  const auto state = GetXboxkrnlState(ks);
  {
    std::scoped_lock lock(state->memory_mutex);
    if (const auto it = state->user_mode_sc_return_pcs.find(syscall_id);
        it != state->user_mode_sc_return_pcs.end()) {
      return it->second;
    }
  }

  const std::vector<XexModule*> modules = ks.module_manager().SnapshotModules();
  for (const XexModule* mod : modules) {
    if (mod == nullptr || mod->base_address() == 0U || mod->mapped_size() < 8U) {
      continue;
    }
    const std::uint32_t mod_base = mod->base_address();
    {
      std::scoped_lock lock(state->memory_mutex);
      if (state->user_mode_scanned_modules.contains(mod_base)) {
        continue;
      }
      state->user_mode_scanned_modules.insert(mod_base);
    }
    const auto mod_size = static_cast<std::uint32_t>(mod->mapped_size());
    std::vector<std::pair<std::uint16_t, std::uint32_t>> discovered;
    for (std::uint32_t off = 4U; off + 4U <= mod_size; off += 4U) {
      const std::uint32_t pc = mod_base + off;
      const auto page_entry = mem->shadow_page_table().LoadAddress(pc);
      if (!page_entry.IsAllocated() || !page_entry.IsReadable() ||
          !memory::HasExecuteAccess(page_entry.Access())) {
        continue;
      }
      if (mem->Read<std::uint32_t>(pc) == k_ppc_sc_opcode) {
        const auto prev = mem->Read<std::uint32_t>(pc - 4U);
        if ((prev & 0xFFFF0000U) == 0x3C000000U) {
          const auto id = static_cast<std::uint16_t>(prev & 0xFFFFU);
          discovered.emplace_back(id, pc + 4U);
        }
      }
    }
    if (!discovered.empty()) {
      std::scoped_lock lock(state->memory_mutex);
      for (const auto& [id, ret_pc] : discovered) {
        state->user_mode_sc_return_pcs.emplace(id, ret_pc);
      }
    }
  }

  std::scoped_lock lock(state->memory_mutex);
  if (const auto it = state->user_mode_sc_return_pcs.find(syscall_id);
      it != state->user_mode_sc_return_pcs.end()) {
    return it->second;
  }
  return lr32;
}

void WriteTrapFrameFromContext(memory::Memory& mem, std::uint32_t trap_frame_va,
                               const cpu::ppc::PPCContext& ctx, std::uint32_t post_sc_iar) {
  mem.ZeroGuest(trap_frame_va, k_trap_frame_size);
  for (std::uint32_t i = 0U; i < cpu::ppc::num_gprs; ++i) {
    mem.Write<std::uint64_t>(trap_frame_va + k_trap_gpr_base_off + (i * 8U), ctx.r[i]);
  }
  mem.Write<std::uint64_t>(trap_frame_va + k_trap_ctr_off, ctx.ctr);
  mem.Write<std::uint32_t>(trap_frame_va + k_trap_cr_off, ctx.GetCr());
  mem.Write<std::uint32_t>(trap_frame_va + k_trap_xer_off, ctx.GetXer());
  mem.Write<std::uint32_t>(trap_frame_va + k_trap_lr_off, static_cast<std::uint32_t>(ctx.lr));
  mem.Write<std::uint32_t>(trap_frame_va + k_trap_iar_off, post_sc_iar);
  mem.Write<std::uint32_t>(trap_frame_va + k_trap_msr_off, ctx.msr);
}

void LoadContextFromTrapFrame(const memory::Memory& mem, std::uint32_t trap_frame_va,
                              cpu::ppc::PPCContext* ctx, std::uint32_t* out_iar) {
  for (std::uint32_t i = 0U; i < cpu::ppc::num_gprs; ++i) {
    ctx->r[i] = mem.Read<std::uint64_t>(trap_frame_va + k_trap_gpr_base_off + (i * 8U));
  }
  ctx->ctr = mem.Read<std::uint64_t>(trap_frame_va + k_trap_ctr_off);
  ctx->SetCr(mem.Read<std::uint32_t>(trap_frame_va + k_trap_cr_off));
  ctx->SetXer(mem.Read<std::uint32_t>(trap_frame_va + k_trap_xer_off));
  ctx->lr = mem.Read<std::uint32_t>(trap_frame_va + k_trap_lr_off);
  ctx->msr = mem.Read<std::uint32_t>(trap_frame_va + k_trap_msr_off);
  if (out_iar != nullptr) {
    *out_iar = mem.Read<std::uint32_t>(trap_frame_va + k_trap_iar_off);
  }
}

[[nodiscard]] bool IsRealThreadOrTitleTermination(const KernelState& ks,
                                                  const XThread* cur) noexcept {
  return (cur != nullptr && cur->IsTerminationRequested()) || ks.IsTitleTerminationRequested() ||
         ks.IsShuttingDown();
}

// Synchronizes Xbox 360 UserMode 64 KiB page-table mappings (`va < 0x80000000`, e.g. XNA
// `RuntimeHost.xex` mapping `0x2xxxxxxx` -> physical RAM backing) into `Memory::virtual_membase()`
// via zero-copy `mach_vm_remap` aliases onto `physical_ram_backing_rw()`.
// NEVER calls `mach_vm_protect` on `physical_ram_backing_rw()`.
void SyncUserModePageTable(KernelState& ks) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || mem->virtual_membase() == nullptr ||
      mem->physical_ram_backing_rw() == nullptr) {
    return;
  }

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->memory_mutex);
  const std::uint32_t page_dir_va = state->user_mode_page_dir_va;
  if (page_dir_va == 0U || !IsMemReadable(mem, page_dir_va, 0x1000U)) {
    return;
  }

  // Cover VA [0x00000000, 0x80000000) = 16 x 128 MiB directory entries = 0x8000 (32,768) 64 KiB
  // pages. Skip page 0 (null guard) and [0x7F000000, 0x80000000) (fastmem MMIO guard window).
  constexpr std::uint32_t k_dir_entries_low2g = 16U;
  constexpr std::uint32_t k_ptes_per_dir = 2048U;  // 8 KiB chunk / 4 bytes per PTE
  constexpr std::uint32_t k_total_low2g_ptes = k_dir_entries_low2g * k_ptes_per_dir;
  if (state->synced_user_mode_ptes.size() != k_total_low2g_ptes) {
    state->synced_user_mode_ptes.assign(k_total_low2g_ptes, 0U);
  }

  std::uint8_t* const va_base = mem->virtual_membase();
  std::uint8_t* const phys_base = mem->physical_ram_backing_rw();
  memory::ShadowPageTable& spt = mem->shadow_page_table();

  for (std::uint32_t dir = 0U; dir < k_dir_entries_low2g; ++dir) {
    const auto chunk_8k = mem->Read<std::uint16_t>(page_dir_va + 0x800U + (dir * 2U));
    if (chunk_8k == 0U) {
      continue;
    }
    const std::uint32_t pt_phys = static_cast<std::uint32_t>(chunk_8k) << 13U;
    if (pt_phys + (k_ptes_per_dir * 4U) > memory::physical_ram_size) {
      continue;
    }
    const auto* pt_words_be = reinterpret_cast<const std::uint32_t*>(phys_base + pt_phys);
    const std::uint32_t base_idx = dir * k_ptes_per_dir;
    for (std::uint32_t j = 0U; j < k_ptes_per_dir; ++j) {
      const std::uint32_t idx = base_idx + j;
      const std::uint32_t va = idx << 16U;
      if (va < 0x00010000U || va >= memory::mmio_region_base) {
        continue;
      }
      const std::uint32_t cur_pte = base::ByteSwap(pt_words_be[j]);
      const std::uint32_t prev_pte = state->synced_user_mode_ptes[idx];
      if (cur_pte == prev_pte) {
        continue;
      }

      const bool cur_valid = (cur_pte & 0x3U) != 0U;
      const bool prev_valid = (prev_pte & 0x3U) != 0U;

      if (!cur_valid) {
        if (prev_valid) {
          const auto dst = reinterpret_cast<mach_vm_address_t>(va_base + va);
          (void)::mach_vm_protect(mach_task_self(), dst, memory::guest_page_size_64k, FALSE,
                                  VM_PROT_NONE);
          spt.SetRange(va >> 12U, 16U, memory::ShadowPageEntry{});
          if ((prev_pte & 0x4U) == 0U && ks.a64_backend() != nullptr &&
              ks.a64_backend()->IsInitialized()) {
            (void)ks.a64_backend()->InvalidateGuestRange(va, memory::guest_page_size_64k);
          }
        }
        state->synced_user_mode_ptes[idx] = 0U;
        continue;
      }

      // Never overwrite an unrelated kernel VirtualHeap page on a fresh UserMode mapping.
      if (!prev_valid && spt.LoadAddress(va).IsAllocated()) {
        continue;
      }

      const std::uint32_t phys_off = cur_pte & 0x1FFF0000U;
      if (phys_off + memory::guest_page_size_64k > memory::physical_ram_size) {
        continue;
      }

      const std::uint32_t prev_phys = prev_pte & 0x1FFF0000U;
      if (!prev_valid || prev_phys != phys_off) {
        const auto expected_dst = reinterpret_cast<mach_vm_address_t>(va_base + va);
        mach_vm_address_t dst = expected_dst;
        const auto src = reinterpret_cast<mach_vm_address_t>(phys_base + phys_off);
        vm_prot_t cur_prot = VM_PROT_NONE;
        vm_prot_t max_prot = VM_PROT_NONE;
        const kern_return_t kr =
            ::mach_vm_remap(mach_task_self(), &dst, memory::guest_page_size_64k, 0U,
                            VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), src, FALSE,
                            &cur_prot, &max_prot, VM_INHERIT_NONE);
        if (kr != KERN_SUCCESS || dst != expected_dst) {
          XELLO_LOG_WARN(base::LogCategory::kKernel,
                         "SyncUserModePageTable: mach_vm_remap failed va=0x{:08X} -> "
                         "phys=0x{:08X} (kr={})",
                         va, phys_off, kr);
          continue;
        }
      }

      // Decode PPC64 HPTE protection bits: bit 2 = NX, bits [1:0] = PP (2=RW, 3=RO/RX).
      // Keep host mapping RW (from physical_ram_backing_rw_) and track guest access in SPT.
      memory::PageAccess access = memory::PageAccess::kReadWrite;
      if ((cur_pte & 0x4U) == 0U) {
        access = ((cur_pte & 0x3U) == 0x2U) ? memory::PageAccess::kExecuteReadWrite
                                            : memory::PageAccess::kExecuteRead;
      } else if ((cur_pte & 0x3U) == 0x3U) {
        access = memory::PageAccess::kReadOnly;
      }
      memory::ShadowPageEntry entry{};
      entry.SetAllocated(true);
      entry.SetAccess(access);
      spt.SetRange(va >> 12U, 16U, entry);
      if (prev_valid && (prev_phys != phys_off || (prev_pte & 0x4U) == 0U) &&
          ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized()) {
        (void)ks.a64_backend()->InvalidateGuestRange(va, memory::guest_page_size_64k);
      }
      state->synced_user_mode_ptes[idx] = cur_pte;
    }
  }
}

}  // namespace

// Ordinal 0x0056 (86): VOID KeContextFromKframes(PKTRAP_FRAME TrapFrame, PCONTEXT ContextFrame)
void KeContextFromKframes(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t trap_frame_va = ArgGuestAddr(ctx, 0U);
  const std::uint32_t context_va = ArgGuestAddr(ctx, 1U);
  if (!IsMemReadable(mem, trap_frame_va, k_trap_frame_size) ||
      !IsMemWritable(mem, context_va, k_ctx_min_size)) {
    ReturnU32(ctx, 0U);
    return;
  }

  auto flags = mem->Read<std::uint32_t>(context_va + k_ctx_flags_off);
  if (flags == 0U) {
    flags = k_ctx_flag_control | k_ctx_flag_integer | k_ctx_flag_floating_point | k_ctx_flag_vector;
  }
  const auto trap_iar = mem->Read<std::uint32_t>(trap_frame_va + k_trap_iar_off);
  const auto trap_sp = static_cast<std::uint32_t>(
      mem->Read<std::uint64_t>(trap_frame_va + k_trap_gpr_base_off + 8U));

  if ((flags & k_ctx_flag_control) != 0U) {
    mem->Write<std::uint32_t>(context_va + k_ctx_msr_off,
                              mem->Read<std::uint32_t>(trap_frame_va + k_trap_msr_off));
    mem->Write<std::uint32_t>(context_va + k_ctx_iar_off, trap_iar);
    mem->Write<std::uint32_t>(context_va + k_ctx_lr_off,
                              mem->Read<std::uint32_t>(trap_frame_va + k_trap_lr_off));
    mem->Write<std::uint64_t>(context_va + k_ctx_ctr_off,
                              mem->Read<std::uint64_t>(trap_frame_va + k_trap_ctr_off));
    mem->Write<std::uint32_t>(context_va + k_ctx_cr_off,
                              mem->Read<std::uint32_t>(trap_frame_va + k_trap_cr_off));
    mem->Write<std::uint32_t>(context_va + k_ctx_xer_off,
                              mem->Read<std::uint32_t>(trap_frame_va + k_trap_xer_off));
  }
  if ((flags & k_ctx_flag_integer) != 0U) {
    for (std::uint32_t i = 0U; i < cpu::ppc::num_gprs; ++i) {
      const auto val = mem->Read<std::uint64_t>(trap_frame_va + k_trap_gpr_base_off + (i * 8U));
      mem->Write<std::uint64_t>(context_va + k_ctx_gpr_base_off + (i * 8U), val);
    }
  }

  const bool want_fp = (flags & k_ctx_flag_floating_point) != 0U;
  const bool want_vec = (flags & k_ctx_flag_vector) != 0U;
  if (want_fp || want_vec) {
    UserModeFpuSnapshot snap{};
    bool has_snap = false;
    if (const XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
      has_snap = LookupUserModeFpuSnapshot(ks, cur->thread_id(), trap_iar, trap_sp, &snap);
    }
    if (want_fp && IsMemWritable(mem, context_va + k_ctx_fpscr_off, k_ctx_fpr_block_size)) {
      const std::uint32_t fpscr = has_snap ? snap.fpscr : ctx.fpscr;
      mem->Write<std::uint64_t>(context_va + k_ctx_fpscr_off, static_cast<std::uint64_t>(fpscr));
      for (std::uint32_t i = 0U; i < cpu::ppc::num_fprs; ++i) {
        const double val = has_snap ? snap.f[i] : ctx.f[i];
        mem->Write<std::uint64_t>(context_va + k_ctx_fpr_base_off + (i * 8U),
                                  std::bit_cast<std::uint64_t>(val));
      }
    }
    if (want_vec && IsMemWritable(mem, context_va + k_ctx_vscr_off, k_ctx_vr_block_size)) {
      const std::uint32_t vscr = has_snap ? snap.vscr : ctx.vscr;
      mem->Write<std::uint32_t>(context_va + k_ctx_vscr_off + 0U, 0U);
      mem->Write<std::uint32_t>(context_va + k_ctx_vscr_off + 4U, 0U);
      mem->Write<std::uint32_t>(context_va + k_ctx_vscr_off + 8U, 0U);
      mem->Write<std::uint32_t>(context_va + k_ctx_vscr_off + 12U, vscr);
      for (std::uint32_t i = 0U; i < cpu::ppc::num_vrs; ++i) {
        const cpu::ppc::Vec128& vec = has_snap ? snap.v[i] : ctx.v[i];
        const std::uint32_t vr_va = context_va + k_ctx_vr_base_off + (i * 16U);
        for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
          mem->Write<std::uint32_t>(vr_va + (lane * 4U), vec.u32[lane]);
        }
      }
    }
  }
  ReturnU32(ctx, 0U);
}

// Ordinal 0x0058 (88): NTSTATUS KeCreateUserMode(ULONG flags, PVOID page_table)
void KeCreateUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t page_dir_va = ArgGuestAddr(ctx, 1U);
  {
    const auto state = GetXboxkrnlState(ks);
    std::scoped_lock lock(state->memory_mutex);
    state->user_mode_page_dir_va = page_dir_va;
    state->synced_user_mode_ptes.clear();
  }
  SyncUserModePageTable(ks);
  ReturnStatus(ctx, x_status_success);
}

// Ordinal 0x005B (91): NTSTATUS KeDeleteUserMode(ULONG flags)
void KeDeleteUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->memory_mutex);
  if (mem != nullptr && mem->IsInitialized() && mem->virtual_membase() != nullptr) {
    for (std::size_t idx = 0U; idx < state->synced_user_mode_ptes.size(); ++idx) {
      if ((state->synced_user_mode_ptes[idx] & 0x3U) != 0U) {
        const auto va = static_cast<std::uint32_t>(idx << 16U);
        const auto dst = reinterpret_cast<mach_vm_address_t>(mem->virtual_membase() + va);
        (void)::mach_vm_protect(mach_task_self(), dst, memory::guest_page_size_64k, FALSE,
                                VM_PROT_NONE);
        mem->shadow_page_table().SetRange(va >> 12U, 16U, memory::ShadowPageEntry{});
      }
    }
  }
  state->synced_user_mode_ptes.clear();
  state->user_mode_page_dir_va = 0U;
  state->user_mode_fpu_snapshots.clear();
  ReturnStatus(ctx, x_status_success);
}

// Ordinal 0x007E (126): VOID KeLeaveUserMode(ULONG exit_status)
// Unwinds out of the active UserMode trap handler and its enclosing `KeEnterUserMode()` call,
// returning `exit_status` as the return value of `KeEnterUserMode()`.
void KeLeaveUserMode(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t exit_status = ArgU32(ctx, 0U);
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    if (XThread::UserModeFrame* frame = cur->ActiveUserModeFrame(); frame != nullptr) {
      frame->leave_status = exit_status;
      frame->leave_requested = true;
    }
  }
  if (auto* gs = cpu::a64::A64ExceptionHandler::CurrentThreadState(); gs != nullptr) {
    gs->termination_requested.store(true, std::memory_order_release);
  }
  ReturnU32(ctx, exit_status);
}

bool DispatchUserModeSyscall(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  XThread* cur = XThread::GetCurrentThread();
  if (cur == nullptr) {
    return false;
  }
  XThread::UserModeFrame* frame = cur->ActiveUserModeFrame();
  if (frame == nullptr || frame->in_trap_handler || frame->trap_handler_va == 0U ||
      frame->trap_frame_va == 0U) {
    return false;
  }
  memory::Memory* mem = ks.memory();
  cpu::a64::A64Backend* backend = ks.a64_backend();
  if (mem == nullptr || !mem->IsInitialized() || backend == nullptr || !backend->IsInitialized()) {
    return false;
  }

  const std::uint32_t post_sc_iar = ResolveUserModeScReturnPc(ks, ctx, frame->current_user_pc);
  if (HleThunkDispatcher::IsHleTraceEnabled()) {
    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "UM-SC> r0=0x{:08X} (id=0x{:X}) lr=0x{:08X} post_iar=0x{:08X} r3=0x{:X} "
                   "r4=0x{:X} r5=0x{:X}",
                   static_cast<std::uint32_t>(ctx.r[0]),
                   static_cast<std::uint32_t>((ctx.r[0] >> 16U) & 0xFFFFU),
                   static_cast<std::uint32_t>(ctx.lr), post_sc_iar, ctx.r[3], ctx.r[4], ctx.r[5]);
  }
  WriteTrapFrameFromContext(*mem, frame->trap_frame_va, ctx, post_sc_iar);

  SavedPpcRegisters saved_user{};
  SavePpcRegisters(ctx, &saved_user);
  RecordUserModeFpuSnapshot(ks, cur->thread_id(), post_sc_iar, static_cast<std::uint32_t>(ctx.r[1]),
                            saved_user);

  // Switch stack (`r1`) and KPCR (`r13`) back to KernelMode for the trap handler while keeping
  // UserMode `r14..r31` live so trap prologues that spill `r14..r31` into `KTRAP_FRAME` capture
  // the exact UserMode non-volatile register state.
  ctx.r[1] = static_cast<std::uint64_t>((frame->kernel_sp - 0x80U) & ~0xFU);
  ctx.r[13] = static_cast<std::uint64_t>(frame->kernel_kpcr);
  ctx.r[3] = 0ULL;  // ExceptionRecord* = nullptr (system call trap)
  ctx.r[4] = static_cast<std::uint64_t>(frame->trap_frame_va);
  ctx.lr = k_user_mode_callback_sentinel_lr;
  ctx.dynamic_blr_target_pc = 0U;
  cpu::ppc::PPCFPSCR::InitHost(ctx.fpscr);

  frame->in_trap_handler = true;
  cpu::a64::GuestFaultRecord trap_fault{};
  (void)backend->ExecuteGuarded(&ctx, frame->trap_handler_va, &trap_fault);
  frame = cur->ActiveUserModeFrame();
  if (frame == nullptr) {
    return true;
  }
  frame->in_trap_handler = false;

  if (frame->leave_requested) {
    if (auto* gs = cpu::a64::A64ExceptionHandler::CurrentThreadState(); gs != nullptr) {
      gs->termination_requested.store(true, std::memory_order_release);
    }
    return true;
  }

  // TrapHandler returned normally via `blr`: reload potentially-mutated UserMode state from
  // KTRAP_FRAME and redirect if TrapHandler modified `Iar`.
  RestorePpcRegisters(saved_user, &ctx);
  std::uint32_t new_iar = post_sc_iar;
  LoadContextFromTrapFrame(*mem, frame->trap_frame_va, &ctx, &new_iar);
  cpu::ppc::PPCFPSCR::InitHost(ctx.fpscr);
  if (new_iar != 0U && new_iar != post_sc_iar) {
    frame->redirect_pc = new_iar;
    frame->redirect_requested = true;
    if (auto* gs = cpu::a64::A64ExceptionHandler::CurrentThreadState(); gs != nullptr) {
      gs->termination_requested.store(true, std::memory_order_release);
    }
  }
  return true;
}

// Ordinal 0x0060 (96): ULONG KeEnterUserMode(PCONTEXT Context, PVOID TrapHandler, ULONG a2, ULONG
// a3)
void KeEnterUserMode(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  cpu::a64::A64Backend* backend = ks.a64_backend();
  XThread* cur = XThread::GetCurrentThread();
  const std::uint32_t context_va = ArgGuestAddr(ctx, 0U);
  const std::uint32_t trap_handler_va = ArgGuestAddr(ctx, 1U);

  if (cur == nullptr || backend == nullptr || !backend->IsInitialized() ||
      !IsMemReadable(mem, context_va, k_ctx_min_size) || trap_handler_va == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::uint32_t trap_frame_va = cur->GetOrAllocateUserModeTrapFrame();
  if (trap_frame_va == 0U) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  SyncUserModePageTable(ks);

  SavedPpcRegisters saved_kernel{};
  SavePpcRegisters(ctx, &saved_kernel);

  cur->user_mode_frames().push_back(XThread::UserModeFrame{
      .trap_handler_va = trap_handler_va,
      .kernel_sp = static_cast<std::uint32_t>(saved_kernel.r[1]),
      .kernel_kpcr = (cur->kpcr_guest_addr() != 0U)
                         ? cur->kpcr_guest_addr()
                         : static_cast<std::uint32_t>(saved_kernel.r[13]),
      .trap_frame_va = trap_frame_va,
  });

  // Load initial UserMode control + integer registers from guest CONTEXT (always load control +
  // integer because callers such as XNA RuntimeHost leave `ContextFlags == 0` on initial entry).
  // Load FPRs/VRs ONLY when explicitly requested by `CONTEXT_FLOATING_POINT` / `CONTEXT_VECTOR` so
  // callers that leave `ContextFlags == 0` or `CONTEXT_CONTROL | CONTEXT_INTEGER` (0x5) preserve
  // live hardware FPR/VR state across syscalls and nested UserMode entries.
  const auto flags = mem->Read<std::uint32_t>(context_va + k_ctx_flags_off);
  std::uint32_t user_pc = mem->Read<std::uint32_t>(context_va + k_ctx_iar_off) & ~3U;
  ctx.msr = mem->Read<std::uint32_t>(context_va + k_ctx_msr_off);
  ctx.lr = mem->Read<std::uint32_t>(context_va + k_ctx_lr_off);
  ctx.ctr = mem->Read<std::uint64_t>(context_va + k_ctx_ctr_off);
  for (std::uint32_t i = 0U; i < cpu::ppc::num_gprs; ++i) {
    ctx.r[i] = mem->Read<std::uint64_t>(context_va + k_ctx_gpr_base_off + (i * 8U));
  }
  ctx.SetCr(mem->Read<std::uint32_t>(context_va + k_ctx_cr_off));
  ctx.SetXer(mem->Read<std::uint32_t>(context_va + k_ctx_xer_off));
  if ((flags & k_ctx_flag_floating_point) != 0U &&
      IsMemReadable(mem, context_va + k_ctx_fpscr_off, k_ctx_fpr_block_size)) {
    ctx.fpscr = static_cast<std::uint32_t>(mem->Read<std::uint64_t>(context_va + k_ctx_fpscr_off));
    for (std::uint32_t i = 0U; i < cpu::ppc::num_fprs; ++i) {
      const auto bits = mem->Read<std::uint64_t>(context_va + k_ctx_fpr_base_off + (i * 8U));
      ctx.f[i] = std::bit_cast<double>(bits);
    }
  }
  if ((flags & k_ctx_flag_vector) != 0U &&
      IsMemReadable(mem, context_va + k_ctx_vscr_off, k_ctx_vr_block_size)) {
    ctx.vscr = mem->Read<std::uint32_t>(context_va + k_ctx_vscr_off + 12U);
    for (std::uint32_t i = 0U; i < cpu::ppc::num_vrs; ++i) {
      const std::uint32_t vr_va = context_va + k_ctx_vr_base_off + (i * 16U);
      for (std::uint32_t lane = 0U; lane < 4U; ++lane) {
        ctx.v[i].u32[lane] = mem->Read<std::uint32_t>(vr_va + (lane * 4U));
      }
    }
  }
  ctx.dynamic_blr_target_pc = 0U;
  if (HleThunkDispatcher::IsHleTraceEnabled()) {
    XELLO_LOG_INFO(base::LogCategory::kKernel,
                   "UM-ENTER> iar=0x{:08X} lr=0x{:08X} sp=0x{:08X} r3=0x{:X} r4=0x{:X} r5=0x{:X}",
                   user_pc, static_cast<std::uint32_t>(ctx.lr),
                   static_cast<std::uint32_t>(ctx.r[1]), ctx.r[3], ctx.r[4], ctx.r[5]);
  }
  cpu::ppc::PPCFPSCR::InitHost(ctx.fpscr);

  std::uint32_t exit_status = 0U;
  while (user_pc != 0U && !IsRealThreadOrTitleTermination(ks, cur)) {
    auto* frame = cur->ActiveUserModeFrame();
    frame->leave_requested = false;
    frame->redirect_requested = false;
    frame->redirect_pc = 0U;
    frame->current_user_pc = user_pc;

    cpu::a64::GuestFaultRecord fault{};
    const bool ok = backend->ExecuteGuarded(&ctx, user_pc, &fault);
    frame = cur->ActiveUserModeFrame();
    if (frame == nullptr) {
      break;
    }

    if (frame->leave_requested) {
      if (!IsRealThreadOrTitleTermination(ks, cur)) {
        if (auto* outer = cpu::a64::A64ExceptionHandler::CurrentThreadState(); outer != nullptr) {
          outer->termination_requested.store(false, std::memory_order_release);
          outer->unwinding_for_termination = false;
        }
      }
      exit_status = frame->leave_status;
      break;
    }

    if (frame->redirect_requested && frame->redirect_pc != 0U) {
      if (!IsRealThreadOrTitleTermination(ks, cur)) {
        if (auto* outer = cpu::a64::A64ExceptionHandler::CurrentThreadState(); outer != nullptr) {
          outer->termination_requested.store(false, std::memory_order_release);
          outer->unwinding_for_termination = false;
        }
      }
      user_pc = frame->redirect_pc & ~3U;
      continue;
    }

    if (!ok && fault.kind != cpu::a64::GuestFaultKind::kNone) {
      const auto sym = backend->symbol_table().LookupHostPc(fault.host_pc);
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "KeEnterUserMode guest fault (sig={}, kind={}, guest=0x{:08X}, "
                     "host_pc=0x{:X}, fn=0x{:08X}) at user_pc=0x{:08X}",
                     fault.signal_number, static_cast<std::uint32_t>(fault.kind), fault.guest_addr,
                     fault.host_pc, sym.has_value() ? sym->guest_addr : 0U, user_pc);
      exit_status = x_status_access_violation;
      break;
    }

    if (ok) {
      // Guest executed `blr` matching HostToGuestThunk's initial LR (e.g., syscall epilogue
      // returning into caller or top-level function returning into the UserMode return stub).
      const auto next_lr = static_cast<std::uint32_t>(ctx.lr) & ~3U;
      if (next_lr == 0U ||
          next_lr == static_cast<std::uint32_t>(k_user_mode_callback_sentinel_lr) ||
          next_lr == 0xDEADBEECU) {
        break;
      }
      user_pc = next_lr;
      continue;
    }

    break;
  }

  cur->user_mode_frames().pop_back();
  RestoreKernelRegistersOnLeaveUserMode(saved_kernel, &ctx);
  cpu::ppc::PPCFPSCR::InitHost(ctx.fpscr);
  ReturnU32(ctx, exit_status);
}

// Ordinal 0x0064 (100): VOID KeFlushUserModeCurrentTb()
void KeFlushUserModeCurrentTb(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  SyncUserModePageTable(ks);
  ReturnU32(ctx, 0U);
}

}  // namespace xello::kernel::xboxkrnl
