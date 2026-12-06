// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/memory.h"

#include "xello/base/cvar.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/heap.h"
#include "xello/memory/module_info.h"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_region.h>
#include <numbers>
#include <vector>

namespace {

[[nodiscard]] std::uint32_t HostProtMask(vm_prot_t prot) noexcept {
  return static_cast<std::uint32_t>(prot);
}

vm_prot_t QueryHostCurrentProt(const void* ptr) {
  auto addr = reinterpret_cast<mach_vm_address_t>(ptr);
  mach_vm_size_t size = 0U;
  natural_t depth = 1U;
  vm_region_submap_info_data_64_t info{};
  mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
  const kern_return_t kr =
      ::mach_vm_region_recurse(mach_task_self(), &addr, &size, &depth,
                               reinterpret_cast<vm_region_recurse_info_t>(&info), &count);
  REQUIRE(kr == KERN_SUCCESS);
  return info.protection;
}

}  // namespace

TEST_CASE("Memory initializes 512 MiB RW backing and zero-copy mirrors cleanly", "[memory][uma]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  REQUIRE(mem.IsInitialized());

  REQUIRE(mem.physical_ram_backing_rw() != nullptr);
  REQUIRE(mem.virtual_membase() != nullptr);
  REQUIRE(mem.dirty_table_base() != nullptr);
  CHECK((reinterpret_cast<std::uintptr_t>(mem.physical_ram_backing_rw()) %
         xello::memory::host_page_size_16k) == 0U);
  CHECK((reinterpret_cast<std::uintptr_t>(mem.virtual_membase()) %
         xello::memory::host_page_size_16k) == 0U);
  CHECK((reinterpret_cast<std::uintptr_t>(mem.dirty_table_base()) %
         xello::memory::cache_line_bytes) == 0U);

  // Verify permanently-RW backing has VM_PROT_READ | VM_PROT_WRITE.
  const std::uint32_t k_rw_mask = HostProtMask(VM_PROT_READ) | HostProtMask(VM_PROT_WRITE);
  const vm_prot_t backing_prot = QueryHostCurrentProt(mem.physical_ram_backing_rw());
  CHECK((HostProtMask(backing_prot) & k_rw_mask) == k_rw_mask);

  // 1. Write via 0xA0000000 + offset and verify mirror coherence across 0xC, backing, and 0xE.
  constexpr std::uint32_t k_phys_offset = 0x00123400U;
  constexpr std::uint32_t k_pattern_a = 0x11223344U;
  mem.Write<std::uint32_t>(xello::memory::physical_mirror_64k_base + k_phys_offset, k_pattern_a);

  CHECK(mem.Read<std::uint32_t>(xello::memory::physical_mirror_16m_base + k_phys_offset) ==
        k_pattern_a);
  CHECK(mem.Read<std::uint32_t>(xello::memory::physical_mirror_4k_base +
                                (k_phys_offset - xello::memory::physical_mirror_4k_offset)) ==
        k_pattern_a);

  // Verify raw big-endian byte layout in physical_ram_backing_rw().
  const std::uint8_t* raw_backing = mem.physical_ram_backing_rw() + k_phys_offset;
  CHECK(raw_backing[0] == 0x11U);
  CHECK(raw_backing[1] == 0x22U);
  CHECK(raw_backing[2] == 0x33U);
  CHECK(raw_backing[3] == 0x44U);

  // 2. Write via 0xC0000000 and verify across 0xA, 0xE, and backing.
  constexpr std::uint64_t k_pattern_c = 0x0123456789ABCDEFULL;
  mem.Write<std::uint64_t>(xello::memory::physical_mirror_16m_base + 0x20000U, k_pattern_c);
  CHECK(mem.Read<std::uint64_t>(xello::memory::physical_mirror_64k_base + 0x20000U) == k_pattern_c);
  CHECK(mem.Read<std::uint64_t>(xello::memory::physical_mirror_4k_base + 0x1F000U) == k_pattern_c);

  // 3. Write via 0xE0000000 -> lands at physical 0x00001000 (+0x1000 offset).
  constexpr std::uint32_t k_pattern_e = 0xCAFEBABEU;
  mem.Write<std::uint32_t>(0xE0000000U, k_pattern_e);
  CHECK(mem.Read<std::uint32_t>(0xA0001000U) == k_pattern_e);
  CHECK(mem.Read<std::uint32_t>(0xC0001000U) == k_pattern_e);
  CHECK(mem.physical_ram_backing_rw()[0x1000U] == 0xCAU);
  CHECK(mem.physical_ram_backing_rw()[0x1003U] == 0xBEU);

  // 4. Wrap-around coherence: 0xFFFFF000 -> physical 0x00000000 via 16 KiB remapped guard tail!
  constexpr std::uint32_t k_wrap_pattern0 = 0xDEADBEEFU;
  mem.Write<std::uint32_t>(0xFFFFF000U, k_wrap_pattern0);
  CHECK(mem.Read<std::uint32_t>(0xA0000000U) == k_wrap_pattern0);
  CHECK(mem.Read<std::uint32_t>(0xC0000000U) == k_wrap_pattern0);
  CHECK(mem.physical_ram_backing_rw()[0] == 0xDEU);
  CHECK(mem.physical_ram_backing_rw()[1] == 0xADU);
  CHECK(mem.physical_ram_backing_rw()[2] == 0xBEU);
  CHECK(mem.physical_ram_backing_rw()[3] == 0xEFU);

  // End of 32-bit guest VA: 0xFFFFFFFC -> physical 0x00000FFC.
  constexpr std::uint32_t k_wrap_end_pattern = 0x55AA33CCU;
  mem.Write<std::uint32_t>(0xFFFFFFFCU, k_wrap_end_pattern);
  CHECK(mem.Read<std::uint32_t>(0xA0000FFCU) == k_wrap_end_pattern);
  CHECK(mem.Read<std::uint32_t>(0xC0000FFCU) == k_wrap_end_pattern);

  // Top physical page (0x1FFFF000) via 0xFFFFE000.
  constexpr std::uint32_t k_top_page_pattern = 0xFEEDFACEU;
  mem.Write<std::uint32_t>(0xFFFFE000U, k_top_page_pattern);
  CHECK(mem.Read<std::uint32_t>(0xA0000000U + 0x1FFFF000U) == k_top_page_pattern);
  CHECK(mem.Read<std::uint32_t>(0xC0000000U + 0x1FFFF000U) == k_top_page_pattern);

  // Bulk CopyToGuest / CopyFromGuest across the 0xFFFFF000 physical wrap boundary.
  std::array<std::uint8_t, 0x2000U> wrap_src{};
  for (std::size_t i = 0U; i < wrap_src.size(); ++i) {
    wrap_src[i] = static_cast<std::uint8_t>((i * 37U + 11U) & 0xFFU);
  }
  mem.CopyToGuest(0xFFFFE800U, wrap_src.data(), wrap_src.size());
  std::array<std::uint8_t, 0x2000U> wrap_dst{};
  mem.CopyFromGuest(wrap_dst.data(), 0xFFFFE800U, wrap_dst.size());
  CHECK(wrap_dst == wrap_src);
  // First 0x800 bytes live at physical 0x1FFFF800; next 0x1800 bytes wrapped to physical
  // 0x00000000.
  CHECK(std::memcmp(mem.physical_ram_backing_rw() + 0x1FFFF800U, wrap_src.data(), 0x800U) == 0);
  CHECK(std::memcmp(mem.physical_ram_backing_rw(), wrap_src.data() + 0x800U, 0x1800U) == 0);

  // Typed big-endian floating-point round-trip.
  constexpr float k_float_val = std::numbers::pi_v<float>;
  constexpr double k_double_val = -std::numbers::e;
  mem.Write<float>(0xA0010000U, k_float_val);
  mem.Write<double>(0xA0010008U, k_double_val);
  CHECK(mem.Read<float>(0xC0010000U) == k_float_val);
  CHECK(mem.Read<double>(0xE000F008U) == k_double_val);

  mem.Shutdown();
  CHECK(!mem.IsInitialized());
}

TEST_CASE("16 KiB/4 KiB shadow pages, protect_zero, scribble_heap, and <= 8 MiB metadata KPI",
          "[memory][heap]") {
  static_assert(sizeof(xello::memory::ShadowPageEntry) == 4U);

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize(xello::memory::MemoryConfig{
      .protect_zero = true,
      .scribble_heap = true,
  }));

  // Metadata KPI: combined metadata outside 512 MiB physical backing must be <= 8 MiB.
  const std::size_t metadata_bytes = mem.TotalMetadataBytes();
  INFO("TotalMetadataBytes() = " << metadata_bytes << " bytes");
  CHECK(metadata_bytes <= xello::memory::max_metadata_budget_bytes);
  CHECK(metadata_bytes >= xello::memory::ShadowPageTable::MetadataBytes() +
                              xello::memory::DirtyTracker::MetadataBytes());

  // 1. protect_zero = true guards 0x0000..0x0FFF logically while allowing 0x1000..0x3FFF probe
  //    inside the same 16 KiB Apple Silicon host page without any host SIGSEGV fault.
  const auto page0 = mem.shadow_page_table().LoadAddress(0x00000000U);
  CHECK(page0.IsAllocated());
  CHECK(page0.IsGuard());
  CHECK(page0.Access() == xello::memory::PageAccess::kNoAccess);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kNoAccess);
  CHECK(!mem.AllocateAt(0x00000000U, 0x1000U, xello::memory::PageAccess::kReadWrite));

  REQUIRE(mem.AllocateAt(0x00001000U, 0x3000U, xello::memory::PageAccess::kReadWrite));
  CHECK(mem.QuerySize(0x00001000U) == 0x3000U);
  CHECK(mem.QuerySize(0x00001500U) == 0x3000U);
  CHECK(mem.QuerySize(0x00002500U) == 0x2000U);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kNoAccess);
  CHECK(mem.shadow_page_table().LoadAddress(0x00000000U).IsGuard());
  CHECK(mem.QueryProtect(0x00001000U) == xello::memory::PageAccess::kReadWrite);
  CHECK(mem.shadow_page_table().HasMixedSubPageState(0x00000000U));

  // Verify scribble_heap (0xCD fill) on newly allocated 0x1000..0x3FFF without host fault.
  CHECK(mem.Read<std::uint32_t>(0x00001000U) == 0xCDCDCDCDU);
  CHECK(mem.Read<std::uint32_t>(0x00003FFCU) == 0xCDCDCDCDU);

  // Write and read back across 0x1000..0x3FFF cleanly (zero host faults).
  mem.Write<std::uint32_t>(0x00001000U, 0xA1B2C3D4U);
  mem.Write<std::uint32_t>(0x00003FFCU, 0x13572468U);
  CHECK(mem.Read<std::uint32_t>(0x00001000U) == 0xA1B2C3D4U);
  CHECK(mem.Read<std::uint32_t>(0x00003FFCU) == 0x13572468U);

  // Re-applying kNoAccess to 0x0000 must NEVER revoke host RW from sibling 0x1000..0x3FFF.
  xello::memory::PageAccess old_access = xello::memory::PageAccess::kReadWrite;
  REQUIRE(mem.Protect(0x00000000U, 0x1000U, xello::memory::PageAccess::kNoAccess, &old_access));
  CHECK(old_access == xello::memory::PageAccess::kNoAccess);
  mem.Write<std::uint32_t>(0x00002000U, 0x99887766U);
  CHECK(mem.Read<std::uint32_t>(0x00002000U) == 0x99887766U);

  // 2. Non-fixed 4 KiB VirtualHeap allocations align to 16 KiB host boundaries by default.
  const std::uint32_t va1 =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t va2 =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(va1 != 0U);
  REQUIRE(va2 != 0U);
  CHECK((va1 % xello::memory::host_page_size_16k) == 0U);
  CHECK((va2 % xello::memory::host_page_size_16k) == 0U);
  CHECK(va1 != va2);
  CHECK(mem.Read<std::uint8_t>(va1) == 0xCDU);
  CHECK(mem.Read<std::uint8_t>(va2) == 0xCDU);

  // 3. Mixed 4 KiB .text (ExecuteRead) + .data (ReadWrite) inside one 16 KiB host page at
  //    XEX2 image base 0x82000000.
  REQUIRE(mem.AllocateAt(0x82000000U, 0x1000U, xello::memory::PageAccess::kExecuteRead));
  REQUIRE(mem.AllocateAt(0x82001000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  REQUIRE(mem.AllocateAt(0x82002000U, 0x1000U, xello::memory::PageAccess::kReadOnly));

  CHECK(mem.QueryProtect(0x82000000U) == xello::memory::PageAccess::kExecuteRead);
  CHECK(mem.QueryProtect(0x82001000U) == xello::memory::PageAccess::kReadWrite);
  CHECK(mem.QueryProtect(0x82002000U) == xello::memory::PageAccess::kReadOnly);
  CHECK(mem.shadow_page_table().HasMixedSubPageState(0x82000000U));

  // Host OS page must NEVER have VM_PROT_EXECUTE (guest PPC code executes in MAP_JIT).
  const std::uint32_t k_rw_mask = HostProtMask(VM_PROT_READ) | HostProtMask(VM_PROT_WRITE);
  const vm_prot_t xex_host_prot = QueryHostCurrentProt(mem.TranslateVirtual(0x82000000U));
  CHECK((HostProtMask(xex_host_prot) & HostProtMask(VM_PROT_EXECUTE)) == 0U);
  CHECK((HostProtMask(xex_host_prot) & k_rw_mask) == k_rw_mask);

  // Mark translated code only on the 0x82000000 sub-page; writing sibling .data succeeds cleanly.
  mem.shadow_page_table().MarkTranslatedCode(0x82000000U, 0x1000U, 0xABCDEFU);
  const auto text_entry = mem.shadow_page_table().LoadAddress(0x82000000U);
  const auto data_entry = mem.shadow_page_table().LoadAddress(0x82001000U);
  CHECK(text_entry.HasTranslatedCode());
  CHECK(text_entry.CodeHash24() == 0xABCDEFU);
  CHECK(!data_entry.HasTranslatedCode());

  mem.Write<std::uint32_t>(0x82001000U, 0x42424242U);
  CHECK(mem.Read<std::uint32_t>(0x82001000U) == 0x42424242U);

  // Deallocating 0x82000000 must keep sibling 0x82001000 accessible.
  std::uint32_t freed_size = 0U;
  REQUIRE(mem.Deallocate(0x82000000U, &freed_size));
  CHECK(freed_size == 0x1000U);
  CHECK(mem.Read<std::uint32_t>(0x82001000U) == 0x42424242U);

  // 4. Unified PhysicalHeap prevents double allocation across 0xA / 0xC / 0xE mirrors and
  //    NEVER mprotects physical_ram_backing_rw_.
  const std::uint32_t phys_a =
      mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite,
                           xello::memory::PhysicalMirror::kMirror64K);
  const std::uint32_t phys_c =
      mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite,
                           xello::memory::PhysicalMirror::kMirror16M);
  const std::uint32_t phys_e =
      mem.AllocatePhysical(0x4000U, 0x4000U, xello::memory::PageAccess::kReadWrite,
                           xello::memory::PhysicalMirror::kMirror4K);
  REQUIRE(phys_a >= 0xA0000000U);
  REQUIRE(phys_c >= 0xC0000000U);
  REQUIRE(phys_e >= 0xE0000000U);
  CHECK((phys_e % 0x4000U) == 0U);
  CHECK(mem.Read<std::uint32_t>(phys_a) == 0xCDCDCDCDU);
  CHECK(mem.Read<std::uint32_t>(phys_c) == 0xCDCDCDCDU);
  CHECK(mem.Read<std::uint32_t>(phys_e) == 0xCDCDCDCDU);

  // Physical pages allocated through 0xA cannot be double-allocated through 0xC or 0xE.
  const std::uint32_t phys_a_raw = xello::memory::Memory::PhysicalMirrorToPhysical(phys_a);
  const std::uint32_t phys_a_in_c = xello::memory::Memory::PhysicalToVirtualMirror(
      phys_a_raw, xello::memory::PhysicalMirror::kMirror16M);
  CHECK(!mem.AllocateAt(phys_a_in_c, 0x1000U, xello::memory::PageAccess::kReadWrite));

  // Protect on physical mirror records logical access without mprotecting backing RW!
  REQUIRE(mem.Protect(phys_a, 0x10000U, xello::memory::PageAccess::kReadOnly));
  CHECK(mem.QueryProtect(phys_a) == xello::memory::PageAccess::kReadOnly);
  CHECK(mem.QueryProtect(phys_a_in_c) == xello::memory::PageAccess::kReadOnly);
  const vm_prot_t backing_prot_after = QueryHostCurrentProt(mem.physical_ram_backing_rw());
  CHECK((HostProtMask(backing_prot_after) & k_rw_mask) == k_rw_mask);

  // 5. protect_zero = false allows null-page read/write (e.g. Saints Row 2006 compatibility).
  xello::memory::Memory mem_no_zero_guard;
  REQUIRE(mem_no_zero_guard.Initialize(xello::memory::MemoryConfig{
      .protect_zero = false,
      .scribble_heap = false,
  }));
  CHECK(mem_no_zero_guard.QueryProtect(0x00000000U) == xello::memory::PageAccess::kReadWrite);
  CHECK(!mem_no_zero_guard.shadow_page_table().LoadAddress(0x00000000U).IsGuard());
  CHECK(mem_no_zero_guard.Read<std::uint32_t>(0x00000000U) == 0U);
  mem_no_zero_guard.Write<std::uint32_t>(0x00000000U, 0x12345678U);
  CHECK(mem_no_zero_guard.Read<std::uint32_t>(0x00000000U) == 0x12345678U);
}

TEST_CASE("Memory uninitialized/reinit lifecycle and bulk Virtual/Physical copy/fill/zero paths",
          "[memory][uma]") {
  // 1. Uninitialized Memory returns safe defaults / no-ops everywhere.
  xello::memory::Memory mem;
  const xello::memory::Memory& const_mem = mem;
  CHECK(!mem.IsInitialized());
  CHECK(mem.dirty_table_base() == nullptr);
  CHECK(const_mem.dirty_table_base() == nullptr);
  CHECK(mem.LookupHeap(0x00010000U) == nullptr);
  CHECK(const_mem.LookupHeap(0x82000000U) == nullptr);
  CHECK(mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite) == 0U);
  CHECK(mem.AllocatePhysical(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite) == 0U);
  CHECK(!mem.AllocateAt(0x82000000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  CHECK(!mem.Deallocate(0x82000000U));
  CHECK(!mem.Protect(0x82000000U, 0x1000U, xello::memory::PageAccess::kReadOnly));
  CHECK(mem.QuerySize(0x82000000U) == 0U);
  CHECK(mem.QueryProtect(0x82000000U) == xello::memory::PageAccess::kNoAccess);
  CHECK(mem.TotalMetadataBytes() >= xello::memory::ShadowPageTable::MetadataBytes());

  std::array<std::uint8_t, 64> tmp{};
  mem.CopyToGuest(0xA0000000U, tmp.data(), tmp.size());
  mem.CopyFromGuest(tmp.data(), 0xA0000000U, tmp.size());
  mem.FillGuest(0xA0000000U, 0x5AU, tmp.size());
  mem.ZeroGuest(0xA0000000U, tmp.size());

  // 2. Initialize, then re-initialize with a different config (exercises Shutdown() inside Init).
  REQUIRE(mem.Initialize(xello::memory::MemoryConfig{.protect_zero = true, .scribble_heap = true}));
  REQUIRE(
      mem.Initialize(xello::memory::MemoryConfig{.protect_zero = true, .scribble_heap = false}));
  CHECK(!mem.Config().scribble_heap);
  CHECK(const_mem.dirty_table_base() != nullptr);

  // LookupHeap across all 5 Xbox 360 regions (both mutable and const).
  CHECK(mem.LookupHeap(0x00010000U) == &mem.virtual_heap_4k());
  CHECK(mem.LookupHeap(0x40010000U) == &mem.virtual_heap_64k());
  CHECK(mem.LookupHeap(0x7FC80000U) == nullptr);
  CHECK(mem.LookupHeap(0x82000000U) == &mem.title_heap());
  CHECK(mem.LookupHeap(0xC0010000U) == &mem.physical_heap());
  CHECK(const_mem.LookupHeap(0x00010000U) == &const_mem.virtual_heap_4k());
  CHECK(const_mem.LookupHeap(0x40010000U) == &const_mem.virtual_heap_64k());
  CHECK(const_mem.LookupHeap(0x7FEA0000U) == nullptr);
  CHECK(const_mem.LookupHeap(0x82000000U) == &const_mem.title_heap());
  CHECK(const_mem.LookupHeap(0xE0010000U) == &const_mem.physical_heap());

  // 3. VirtualHeap 64 KiB + CopyToGuest / CopyFromGuest / FillGuest / ZeroGuest + null/zero guards.
  const std::uint32_t va64 =
      mem.AllocateVirtual(0x20000U, 0x10000U, xello::memory::PageAccess::kReadWrite, true);
  REQUIRE(va64 >= 0x40000000U);
  REQUIRE(va64 < 0x7F000000U);
  CHECK(mem.QuerySize(va64) == 0x20000U);

  mem.CopyToGuest(va64, nullptr, 16U);
  mem.CopyToGuest(va64, tmp.data(), 0U);
  mem.CopyFromGuest(nullptr, va64, 16U);
  mem.CopyFromGuest(tmp.data(), va64, 0U);
  mem.FillGuest(va64, 0xABU, 0U);

  std::array<std::uint8_t, 256> pattern{};
  for (std::size_t i = 0U; i < pattern.size(); ++i) {
    pattern[i] = static_cast<std::uint8_t>(i ^ 0x5AU);
  }
  mem.CopyToGuest(va64 + 0x100U, pattern.data(), pattern.size());
  std::array<std::uint8_t, 256> readback{};
  mem.CopyFromGuest(readback.data(), va64 + 0x100U, readback.size());
  CHECK(readback == pattern);

  mem.FillGuest(va64, 0x3CU, 128U);
  CHECK(mem.Read<std::uint32_t>(va64) == 0x3C3C3C3CU);
  mem.ZeroGuest(va64, 128U);
  CHECK(mem.Read<std::uint32_t>(va64) == 0U);

  // 4. FillGuest / ZeroGuest across physical wrap boundary (0xFFFFE800 -> wraps into phys 0x0).
  mem.dirty_tracker().ResetAllClean();
  mem.FillGuest(0xFFFFE800U, 0xA5U, 0x2000U);
  CHECK(mem.physical_ram_backing_rw()[0x1FFFF800U] == 0xA5U);
  CHECK(mem.physical_ram_backing_rw()[0x00000000U] == 0xA5U);
  CHECK(mem.physical_ram_backing_rw()[0x000017FFU] == 0xA5U);
  CHECK(mem.dirty_tracker().IsPageDirty(0U));
  CHECK(mem.dirty_tracker().IsPageDirty(1U));
  CHECK(mem.dirty_tracker().IsPageDirty(xello::memory::physical_page_count_4k - 1U));

  mem.ZeroGuest(0xFFFFE800U, 0x2000U);
  CHECK(mem.physical_ram_backing_rw()[0x1FFFF800U] == 0U);
  CHECK(mem.physical_ram_backing_rw()[0x00000000U] == 0U);
}

TEST_CASE("VirtualHeap and PhysicalHeap edge cases, top-down, 0xE alignment, and deallocation",
          "[memory][heap]") {
  xello::memory::Memory mem;
  REQUIRE(
      mem.Initialize(xello::memory::MemoryConfig{.protect_zero = true, .scribble_heap = false}));

  // --- VirtualHeap coverage ---
  auto& v4k = mem.virtual_heap_4k();
  CHECK(v4k.Type() == xello::memory::HeapType::kVirtual);
  CHECK(v4k.HeapBase() == 0U);
  CHECK(v4k.HeapSize() == 0x40000000U);
  CHECK(v4k.PageSize() == 0x1000U);
  CHECK(v4k.TotalPageCount() == (0x40000000U / 0x1000U));
  CHECK(v4k.IsZeroPageProtected());
  const std::uint32_t baseline_v4k_pages = v4k.AllocatedPageCount();
  CHECK(baseline_v4k_pages == 1U);

  // Invalid sizes, non-power-of-two alignment, top-down, and 64-page full bitmap word skip.
  CHECK(v4k.Allocate(0U, 0x1000U, xello::memory::PageAccess::kReadWrite) == 0U);
  CHECK(v4k.Allocate(0x40000001U, 0x1000U, xello::memory::PageAccess::kReadWrite) == 0U);

  const std::uint32_t npot_aligned =
      v4k.Allocate(0x2000U, 12000U, xello::memory::PageAccess::kReadWrite);  // rounds to 16384
  REQUIRE(npot_aligned != 0U);
  CHECK((npot_aligned % 16384U) == 0U);

  // Non-16K aligned allocation with zero_initialize = false.
  const std::uint32_t raw_4k =
      v4k.Allocate(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite,
                   xello::memory::AllocationFlags{
                       .top_down = false, .align_to_host_16k = false, .zero_initialize = false});
  REQUIRE(raw_4k != 0U);

  // Top-down allocation in VirtualHeap.
  const std::uint32_t td1 = v4k.Allocate(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite,
                                         xello::memory::AllocationFlags{.top_down = true});
  const std::uint32_t td2 = v4k.Allocate(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite,
                                         xello::memory::AllocationFlags{.top_down = true});
  REQUIRE(td1 != 0U);
  REQUIRE(td2 != 0U);
  CHECK(td2 < td1);

  // Fill a 64-page aligned run so bitmap word becomes ~0ULL, then test forward wrap-around scan.
  REQUIRE(v4k.AllocateAt(0x00040000U, 64U * 0x1000U, xello::memory::PageAccess::kReadWrite));
  const std::uint32_t after_full_word =
      v4k.Allocate(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(after_full_word != 0U);
  CHECK(v4k.Deallocate(npot_aligned));
  CHECK(v4k.Deallocate(raw_4k));
  CHECK(v4k.Deallocate(td1));
  CHECK(v4k.Deallocate(td2));
  CHECK(v4k.Deallocate(0x00040000U));
  CHECK(v4k.Deallocate(after_full_word));
  CHECK(v4k.AllocatedPageCount() == baseline_v4k_pages);

  // VirtualHeap error paths: AllocateAt, Deallocate, Protect, QuerySize, QueryProtect.
  CHECK(!v4k.AllocateAt(0x00010000U, 0U, xello::memory::PageAccess::kReadWrite));
  CHECK(!v4k.AllocateAt(0x50000000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  CHECK(!v4k.AllocateAt(0x3FFFF000U, 0x2000U, xello::memory::PageAccess::kReadWrite));
  CHECK(!v4k.Deallocate(0x50000000U));
  CHECK(!v4k.Deallocate(0x00080000U));
  CHECK(!v4k.Protect(0x00010000U, 0U, xello::memory::PageAccess::kReadOnly));
  CHECK(!v4k.Protect(0x50000000U, 0x1000U, xello::memory::PageAccess::kReadOnly));
  CHECK(!v4k.Protect(0x3FFFF000U, 0x2000U, xello::memory::PageAccess::kReadOnly));
  CHECK(!v4k.Protect(0x00080000U, 0x1000U, xello::memory::PageAccess::kReadOnly));
  CHECK(v4k.QuerySize(0x50000000U) == 0U);
  CHECK(v4k.QuerySize(0x00000500U) == 0U);
  CHECK(v4k.QueryProtect(0x50000000U) == xello::memory::PageAccess::kNoAccess);

  // QuerySize remaining-bytes & gap check between two allocations.
  REQUIRE(v4k.AllocateAt(0x00100000U, 0x2000U, xello::memory::PageAccess::kReadWrite));
  REQUIRE(v4k.AllocateAt(0x00200000U, 0x2000U, xello::memory::PageAccess::kReadWrite));
  CHECK(v4k.QuerySize(0x00100000U) == 0x2000U);
  CHECK(v4k.QuerySize(0x00101000U) == 0x1000U);
  CHECK(v4k.QuerySize(0x00150000U) == 0U);
  CHECK(v4k.Deallocate(0x00100000U));
  CHECK(v4k.Deallocate(0x00200000U));

  // --- PhysicalHeap coverage ---
  auto& pheap = mem.physical_heap();
  CHECK(pheap.Type() == xello::memory::HeapType::kPhysical);
  CHECK(pheap.HeapBase() == xello::memory::physical_mirror_64k_base);
  CHECK(pheap.HeapSize() == xello::memory::physical_ram_size);
  CHECK(pheap.PageSize() == xello::memory::guest_page_size_4k);
  CHECK(pheap.TotalPageCount() == xello::memory::physical_page_count_4k);
  CHECK(pheap.AllocatedPageCount() == 0U);
  CHECK(pheap.MetadataBytes() > 0U);

  // Invalid sizes & default alignment (alignment == 0) across all 3 mirrors.
  CHECK(pheap.Allocate(0U, 0U, xello::memory::PageAccess::kReadWrite) == 0U);
  CHECK(pheap.Allocate(0x20000001U, 0U, xello::memory::PageAccess::kReadWrite) == 0U);
  const std::uint32_t pa0 = pheap.Allocate(0x4000U, 0U, xello::memory::PageAccess::kReadWrite);
  const std::uint32_t pc0 =
      pheap.AllocateInMirror(xello::memory::PhysicalMirror::kMirror16M, 0x4000U, 0U,
                             xello::memory::PageAccess::kReadWrite);
  const std::uint32_t pe0 = pheap.AllocateInMirror(
      xello::memory::PhysicalMirror::kMirror4K, 0x4000U, 0U, xello::memory::PageAccess::kReadWrite,
      xello::memory::AllocationFlags{.align_to_host_16k = false});
  const std::uint32_t pe16 = pheap.AllocateInMirror(
      xello::memory::PhysicalMirror::kMirror4K, 0x4000U, 0U, xello::memory::PageAccess::kReadWrite,
      xello::memory::AllocationFlags{.align_to_host_16k = true});
  REQUIRE(pa0 >= 0xA0000000U);
  REQUIRE(pc0 >= 0xC0000000U);
  REQUIRE(pe0 >= 0xE0000000U);
  REQUIRE(pe16 >= 0xE0000000U);
  CHECK((pa0 % 0x10000U) == 0U);
  CHECK((pc0 % 0x10000U) == 0U);
  CHECK((pe16 % 0x4000U) == 0U);

  // Top-down allocations in PhysicalHeap across 0xA and 0xE mirrors with 64 KiB alignment.
  const std::uint32_t ptd_a = pheap.AllocateInMirror(
      xello::memory::PhysicalMirror::kMirror64K, 0x10000U, 0x10000U,
      xello::memory::PageAccess::kReadWrite, xello::memory::AllocationFlags{.top_down = true});
  const std::uint32_t ptd_e = pheap.AllocateInMirror(
      xello::memory::PhysicalMirror::kMirror4K, 0x10000U, 0x10000U,
      xello::memory::PageAccess::kReadWrite, xello::memory::AllocationFlags{.top_down = true});
  REQUIRE(ptd_a >= 0xA0000000U);
  REQUIRE(ptd_e >= 0xE0000000U);
  CHECK((ptd_a % 0x10000U) == 0U);
  CHECK((ptd_e % 0x10000U) == 0U);

  // QuerySize across exact base, sub-page offset, interior pages (remaining bytes matching
  // Xbox 360 MmQueryAllocationSize / PFN-end walk), all 3 mirrors, and unallocated gaps.
  CHECK(pheap.QuerySize(0x00010000U) == 0U);
  CHECK(pheap.QuerySize(0xA0000000U) == 0U);
  CHECK(pheap.QuerySize(pa0) == 0x4000U);
  CHECK(pheap.QuerySize(pa0 + 0x0234U) == 0x4000U);
  CHECK(pheap.QuerySize(pa0 + 0x1234U) == 0x3000U);
  const std::uint32_t pa0_as_c = xello::memory::PhysicalHeap::PhysicalToMirrorAddress(
      xello::memory::PhysicalHeap::MirrorAddressToPhysical(pa0),
      xello::memory::PhysicalMirror::kMirror16M);
  CHECK(pheap.QuerySize(pa0_as_c + 0x2000U) == 0x2000U);
  const std::uint32_t pa0_as_e = xello::memory::PhysicalHeap::PhysicalToMirrorAddress(
      xello::memory::PhysicalHeap::MirrorAddressToPhysical(pa0),
      xello::memory::PhysicalMirror::kMirror4K);
  // MCLA 4-slot physical arena invariant: slot_va + QuerySize(slot_va) == arena_end across slots.
  for (std::uint32_t slot = 0U; slot < 4U; ++slot) {
    const std::uint32_t slot_va = pa0_as_e + slot * 0x1000U;
    CHECK(slot_va + pheap.QuerySize(slot_va) == pa0_as_e + 0x4000U);
  }
  CHECK(pheap.QuerySize(pa0 + 0x8000U) == 0U);

  // AllocateAt physical page 0 via wrap-around 0xFFFFF000 + Protect + Deallocate cross-mirror.
  REQUIRE(pheap.AllocateAt(0xFFFFF000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  CHECK(pheap.QuerySize(0xA0000000U) == 0x1000U);
  CHECK(pheap.QuerySize(0xFFFFF000U) == 0x1000U);
  xello::memory::PageAccess prev_phys_access = xello::memory::PageAccess::kNoAccess;
  REQUIRE(
      pheap.Protect(0xFFFFF000U, 0x1000U, xello::memory::PageAccess::kReadOnly, &prev_phys_access));
  CHECK(prev_phys_access == xello::memory::PageAccess::kReadWrite);
  CHECK(pheap.QueryProtect(0xA0000000U) == xello::memory::PageAccess::kReadOnly);
  CHECK(pheap.QueryProtect(0xC0000000U) == xello::memory::PageAccess::kReadOnly);
  CHECK(pheap.QueryProtect(0xFFFFF000U) == xello::memory::PageAccess::kReadOnly);

  std::uint32_t phys_freed = 0U;
  REQUIRE(pheap.Deallocate(0xA0000000U, &phys_freed));
  CHECK(phys_freed == 0x1000U);
  CHECK(pheap.QueryProtect(0xFFFFF000U) == xello::memory::PageAccess::kNoAccess);

  // PhysicalHeap error paths: AllocateAt, Protect, Deallocate, QueryProtect.
  CHECK(!pheap.AllocateAt(0xA0000000U, 0U, xello::memory::PageAccess::kReadWrite));
  CHECK(!pheap.AllocateAt(0x10000000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  CHECK(!pheap.AllocateAt(0xBFFFF000U, 0x2000U, xello::memory::PageAccess::kReadWrite));
  CHECK(!pheap.Protect(0xA0000000U, 0U, xello::memory::PageAccess::kReadOnly));
  CHECK(!pheap.Protect(0x10000000U, 0x1000U, xello::memory::PageAccess::kReadOnly));
  CHECK(!pheap.Protect(0xBFFFF000U, 0x2000U, xello::memory::PageAccess::kReadOnly));
  CHECK(!pheap.Protect(0xA0000000U, 0x1000U, xello::memory::PageAccess::kReadOnly));
  CHECK(!pheap.Deallocate(0x10000000U));
  CHECK(!pheap.Deallocate(0xA0000000U));
  CHECK(pheap.QueryProtect(0x10000000U) == xello::memory::PageAccess::kNoAccess);

  // Free remaining physical allocations (including cross-mirror free) and verify count returns to
  // 0.
  REQUIRE(pheap.Deallocate(pa0_as_c));
  REQUIRE(pheap.Deallocate(pc0));
  REQUIRE(pheap.Deallocate(pe0));
  REQUIRE(pheap.Deallocate(pe16));
  REQUIRE(pheap.Deallocate(ptd_a));
  REQUIRE(pheap.Deallocate(ptd_e));
  CHECK(pheap.AllocatedPageCount() == 0U);
}

TEST_CASE("CPU-OPT-6: [0x7F000000, +16 MiB) fastmem MMIO guard stays VM_PROT_NONE & C++-safe",
          "[memory][mmio][sprint5]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  CHECK(mem.IsFastmemMmioGuardActive());

  // 1. Virtual MMIO guard window is strictly VM_PROT_NONE across start, GPU, XMA, and end pages,
  //    while physical_ram_backing_rw() remains permanently VM_PROT_READ | VM_PROT_WRITE!
  for (const std::uint32_t va : {0x7F000000U, 0x7FC80000U, 0x7FEA0000U, 0x7FFFC000U}) {
    CHECK(QueryHostCurrentProt(mem.TranslateVirtual(va)) == VM_PROT_NONE);
    CHECK(mem.TranslateVirtualSafe(va) == nullptr);
  }
  const std::uint32_t k_rw_mask = HostProtMask(VM_PROT_READ) | HostProtMask(VM_PROT_WRITE);
  const vm_prot_t backing_prot = QueryHostCurrentProt(mem.physical_ram_backing_rw());
  CHECK((HostProtMask(backing_prot) & k_rw_mask) == k_rw_mask);
  CHECK(mem.TranslateVirtualSafe(0xA0000000U) == mem.TranslateVirtual(0xA0000000U));

  // 2. Software Memory::Read*/Write*, FillGuest, CopyToGuest, CopyFromGuest never fault on
  //    unregistered 0x7Fxxxxxx addresses and accurately route registered MMIO in big-endian order!
  CHECK(mem.Read<std::uint8_t>(0x7F123456U) == 0U);
  CHECK(mem.Read<std::uint16_t>(0x7F123456U) == 0U);
  CHECK(mem.Read<std::uint32_t>(0x7F123454U) == 0U);
  CHECK(mem.Read<std::uint64_t>(0x7F123450U) == 0ULL);
  mem.Write<std::uint8_t>(0x7F123456U, 0xABU);
  mem.Write<std::uint16_t>(0x7F123456U, 0x1234U);
  mem.Write<std::uint32_t>(0x7F123454U, 0xDEADBEEFU);
  mem.Write<std::uint64_t>(0x7F123450U, 0x0123456789ABCDEFULL);
  mem.ZeroGuest(0x7F200000U, 32U);

  std::uint32_t reg_a = 0U;
  std::uint32_t reg_b = 0U;
  REQUIRE(mem.mmio_registry().RegisterRange(
      0x7FC80000U, 0x1000U,
      [&](std::uint32_t addr) -> std::uint32_t {
        if (addr == 0x7FC80000U) {
          return reg_a;
        }
        return (addr == 0x7FC80004U) ? reg_b : 0U;
      },
      [&](std::uint32_t addr, std::uint32_t val) {
        if (addr == 0x7FC80000U) {
          reg_a = val;
        } else if (addr == 0x7FC80004U) {
          reg_b = val;
        }
      }));

  mem.Write<std::uint64_t>(0x7FC80000U, 0x1122334455667788ULL);
  CHECK(reg_a == 0x11223344U);
  CHECK(reg_b == 0x55667788U);
  CHECK(mem.Read<std::uint64_t>(0x7FC80000U) == 0x1122334455667788ULL);
  CHECK(mem.Read<std::uint8_t>(0x7FC80000U) == 0x11U);
  CHECK(mem.Read<std::uint8_t>(0x7FC80003U) == 0x44U);
  CHECK(mem.Read<std::uint16_t>(0x7FC80002U) == 0x3344U);
  mem.Write<std::uint16_t>(0x7FC80002U, 0x99AAU);
  CHECK(reg_a == 0x112299AAU);

  // 3. [APP-NEW-02]: Canonical `memory.protect_zero` & `memory.scribble_heap` CVars are registered
  //    idempotently in `src/memory/memory.cc` and honored by `Memory::Initialize`.
  xello::memory::RegisterMemoryCVars();
  xello::memory::RegisterMemoryCVars();
  auto& cvars = xello::base::CVarRegistry::Instance();
  const auto orig_pz = cvars.Find("memory.protect_zero");
  const auto orig_sh = cvars.Find("memory.scribble_heap");
  REQUIRE(orig_pz.has_value());
  REQUIRE(orig_sh.has_value());

  REQUIRE(cvars.Set<bool>("memory.protect_zero", false, xello::base::CVarSource::kProfileToml));
  REQUIRE(cvars.Set<bool>("memory.scribble_heap", true, xello::base::CVarSource::kProfileToml));
  {
    xello::memory::Memory cvar_mem;
    REQUIRE(cvar_mem.Initialize());
    CHECK(!cvar_mem.Config().protect_zero);
    CHECK(cvar_mem.Config().scribble_heap);
    CHECK(cvar_mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kReadWrite);
    const std::uint32_t alloc_va =
        cvar_mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
    REQUIRE(alloc_va != 0U);
    CHECK(cvar_mem.Read<std::uint32_t>(alloc_va) == 0xCDCDCDCDU);
  }
  // Restore defaults cleanly on just these two CVars without clearing other subsystems' CVars.
  cvars.Register<bool>("memory", "protect_zero", true).ResetToDefault();
  cvars.Register<bool>("memory", "scribble_heap", false).ResetToDefault();
  CHECK(cvars.Get<bool>("memory.protect_zero").value_or(false));
  CHECK(!cvars.Get<bool>("memory.scribble_heap").value_or(true));
}

TEST_CASE("S6-APP-01: Memory::SetProtectZero and SetScribbleHeap toggle live heaps post-init",
          "[memory][sprint7]") {
  xello::memory::MemoryConfig cfg{};
  cfg.protect_zero = true;
  cfg.scribble_heap = false;

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize(cfg));
  CHECK(mem.Config().protect_zero);
  CHECK(!mem.Config().scribble_heap);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kNoAccess);

  // Baseline allocation with scribble_heap = false must be zero-filled.
  const std::uint32_t va_zero =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(va_zero != 0U);
  CHECK(mem.Read<std::uint32_t>(va_zero) == 0U);

  // Toggle scribble_heap ON at runtime -> subsequent virtual & physical allocations fill 0xCD!
  mem.SetScribbleHeap(true);
  CHECK(mem.Config().scribble_heap);
  const std::uint32_t va_4k =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(va_4k != 0U);
  CHECK(mem.Read<std::uint32_t>(va_4k) == 0xCDCDCDCDU);

  const std::uint32_t va_64k =
      mem.AllocateVirtual(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite, true);
  REQUIRE(va_64k != 0U);
  CHECK(mem.Read<std::uint32_t>(va_64k) == 0xCDCDCDCDU);

  const std::uint32_t phys_scrib =
      mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite,
                           xello::memory::PhysicalMirror::kMirror64K);
  REQUIRE(phys_scrib != 0U);
  CHECK(mem.Read<std::uint32_t>(phys_scrib) == 0xCDCDCDCDU);

  // Toggle scribble_heap back OFF -> new allocations are zero-filled again.
  mem.SetScribbleHeap(false);
  CHECK(!mem.Config().scribble_heap);
  const std::uint32_t va_zero2 =
      mem.AllocateVirtual(0x1000U, 0x1000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(va_zero2 != 0U);
  CHECK(mem.Read<std::uint32_t>(va_zero2) == 0U);

  // Toggle protect_zero OFF -> zero page becomes ReadWrite, then ON -> back to NoAccess.
  mem.SetProtectZero(false);
  CHECK(!mem.Config().protect_zero);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kReadWrite);

  mem.SetProtectZero(true);
  CHECK(mem.Config().protect_zero);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kNoAccess);
}

TEST_CASE("S7-CPU-06: VirtualHeap Deallocate MADV_FREE & SetProtectZero page-0 guard",
          "[memory][sprint8]") {
  xello::memory::MemoryConfig cfg{};
  cfg.protect_zero = true;
  cfg.scribble_heap = false;

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize(cfg));

  // 1. Deallocating one 4 KiB page inside a shared 16 KiB host page MUST NOT MADV_FREE its
  //    live sibling 4 KiB page; deallocating a full 16 KiB-aligned allocation reclaims cleanly.
  constexpr std::uint32_t k_sib_a = 0x00020000U;
  constexpr std::uint32_t k_sib_b = 0x00021000U;
  REQUIRE(mem.AllocateAt(k_sib_a, 0x1000U, xello::memory::PageAccess::kReadWrite));
  REQUIRE(mem.AllocateAt(k_sib_b, 0x1000U, xello::memory::PageAccess::kReadWrite));
  mem.Write<std::uint32_t>(k_sib_a, 0xAAAAAAAAU);
  mem.Write<std::uint32_t>(k_sib_b, 0x55555555U);

  REQUIRE(mem.Deallocate(k_sib_a));
  CHECK(mem.Read<std::uint32_t>(k_sib_b) == 0x55555555U);
  REQUIRE(mem.Deallocate(k_sib_b));

  // Full 64 KiB aligned allocation -> write -> deallocate (exercises MADV_FREE path) -> re-alloc!
  constexpr std::uint32_t k_big = 0x00040000U;
  REQUIRE(mem.AllocateAt(k_big, 0x10000U, xello::memory::PageAccess::kReadWrite));
  mem.Write<std::uint32_t>(k_big, 0xCAFEBABEU);
  mem.Write<std::uint32_t>(k_big + 0xF000U, 0xDEADBEEFU);
  REQUIRE(mem.Deallocate(k_big));
  REQUIRE(mem.AllocateAt(k_big, 0x10000U, xello::memory::PageAccess::kReadWrite));
  CHECK(mem.Read<std::uint32_t>(k_big) == 0U);
  CHECK(mem.Read<std::uint32_t>(k_big + 0xF000U) == 0U);
  REQUIRE(mem.Deallocate(k_big));

  // 2. Once guest code explicitly protects page 0 (Protect(0, 0x1000, kReadWrite)) and
  //    writes data there, subsequent SetProtectZero(true/false) calls MUST NOT strip permissions
  //    or zero-wipe the live guest page!
  REQUIRE(mem.Protect(0x00000000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  mem.Write<std::uint32_t>(0x00000000U, 0x12345678U);
  mem.SetProtectZero(false);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kReadWrite);
  CHECK(mem.Read<std::uint32_t>(0x00000000U) == 0x12345678U);
  mem.SetProtectZero(true);
  CHECK(mem.QueryProtect(0x00000000U) == xello::memory::PageAccess::kReadWrite);
  CHECK(mem.Read<std::uint32_t>(0x00000000U) == 0x12345678U);
}

TEST_CASE("Sprint10 DirtyTracker NEON vectorized scan and 4-way parallel CRC32C exact parity",
          "[memory][dirty][crc32][sprint10]") {
  using xello::memory::DirtyConsumer;
  using xello::memory::DirtyTracker;

  // 1. Exhaustive alignment/offset coverage across NEON 64-page, 16-page, 8-page, and scalar
  //    tails for ALL 8 independent DirtyConsumer bit lanes.
  auto tracker = std::make_unique<DirtyTracker>();
  for (std::uint8_t c_idx = 0U; c_idx < xello::memory::dirty_consumer_count; ++c_idx) {
    const auto consumer = static_cast<DirtyConsumer>(c_idx);
    const auto sibling = static_cast<DirtyConsumer>((c_idx + 1U) & 7U);

    // Probe offsets 0..135 across unaligned start page 3 (covers prologue + 64B + 16B + 8B + tail).
    constexpr std::uint32_t k_base_page = 3U;
    constexpr std::uint32_t k_span_pages = 136U;
    for (std::uint32_t rel :
         {0U, 1U, 12U, 13U, 15U, 16U, 28U, 29U, 44U, 60U, 76U, 77U, 92U, 108U, 124U, 131U, 135U}) {
      tracker->ResetAllClean();
      const std::uint32_t target_page = k_base_page + rel;
      tracker->MarkPageDirty(target_page);

      REQUIRE(tracker->HasDirtyPagesInRange(k_base_page * DirtyTracker::page_size,
                                            k_span_pages * DirtyTracker::page_size, consumer));

      std::vector<std::uint32_t> found;
      const std::uint32_t consumed = tracker->ConsumeDirtyPagesInRange(
          k_base_page * DirtyTracker::page_size, k_span_pages * DirtyTracker::page_size,
          [&](std::uint32_t p) { found.push_back(p); }, consumer);
      REQUIRE(consumed == 1U);
      REQUIRE(found == std::vector<std::uint32_t>{target_page});
      CHECK_FALSE(tracker->HasDirtyPagesInRange(k_base_page * DirtyTracker::page_size,
                                                k_span_pages * DirtyTracker::page_size, consumer));
      // Sibling consumer must still observe the exact same page dirty!
      CHECK(tracker->HasDirtyPagesInRange(k_base_page * DirtyTracker::page_size,
                                          k_span_pages * DirtyTracker::page_size, sibling));
    }
  }

  // 2. Full 512 MiB (131,072-page) sparse scan accuracy across entire physical space.
  tracker->ResetAllClean();
  const std::vector<std::uint32_t> sparse_pages = {0U,  1U,   15U,    16U,    63U,
                                                   64U, 127U, 65535U, 65536U, 131071U};
  for (const std::uint32_t p : sparse_pages) {
    tracker->MarkPageDirty(p);
  }
  std::vector<std::uint32_t> scanned;
  const std::uint32_t total = tracker->ConsumeDirtyPagesInRange(
      0U, static_cast<std::uint32_t>(xello::memory::physical_ram_size),
      [&](std::uint32_t p) { scanned.push_back(p); }, DirtyConsumer::kSmcValidator);
  REQUIRE(total == sparse_pages.size());
  REQUIRE(scanned == sparse_pages);
  CHECK_FALSE(tracker->HasDirtyPagesInRange(
      0U, static_cast<std::uint32_t>(xello::memory::physical_ram_size),
      DirtyConsumer::kSmcValidator));

  // 3. Bit-exact software CRC32C Castagnoli parity across 4-way 4 KiB, 4-way 1 KiB, 64 B, tail
  //    lengths, non-zero seeds, and unaligned pointers.
  const auto software_crc32c = [](const std::uint8_t* data, std::size_t len,
                                  std::uint32_t seed) -> std::uint32_t {
    std::uint32_t crc = ~seed;
    for (std::size_t i = 0U; i < len; ++i) {
      crc ^= data[i];
      for (int bit = 0; bit < 8; ++bit) {
        crc = (crc >> 1U) ^ (0x82F63B78U & (0U - (crc & 1U)));
      }
    }
    return ~crc;
  };

  std::vector<std::uint8_t> buf(9230U);
  for (std::size_t i = 0U; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>(((i * 197U) ^ (i >> 3U) ^ 0x5AU) & 0xFFU);
  }

  for (const std::uint32_t seed : {0U, 0x12345678U, 0xDEADBEEFU, 0xFFFFFFFFU}) {
    for (const std::size_t align_off : {0U, 1U, 3U, 7U}) {
      for (const std::size_t len : {0U, 1U, 7U, 8U, 63U, 64U, 255U, 256U, 1023U, 1024U, 1025U,
                                    2048U, 4095U, 4096U, 4097U, 8192U, 9217U}) {
        const std::uint32_t hw = DirtyTracker::HashBytes(buf.data() + align_off, len, seed);
        const std::uint32_t sw = software_crc32c(buf.data() + align_off, len, seed);
        REQUIRE(hw == sw);
      }
      REQUIRE(DirtyTracker::HashPage4K(buf.data() + align_off, seed) ==
              software_crc32c(buf.data() + align_off, 4096U, seed));
    }
  }
}

TEST_CASE(
    "[P1-MEM-06] 16 KiB host PAGE_GUARD intersection restricts virtual_membase to VM_PROT_NONE",
    "[memory][heap][guard][sprint13]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize(xello::memory::MemoryConfig{
      .protect_zero = true,
      .scribble_heap = false,
  }));

  // 1. With protect_zero = true and sibling 0x1000..0x3FFF allocated RW, host 16 KiB page 0x0000
  //    MUST be VM_PROT_NONE in virtual_membase_, while host Read/Write on sibling pages still work!
  REQUIRE(mem.AllocateAt(0x00001000U, 0x3000U, xello::memory::PageAccess::kReadWrite));
  CHECK(QueryHostCurrentProt(mem.TranslateVirtual(0x00000000U)) == VM_PROT_NONE);
  mem.Write<std::uint32_t>(0x00001000U, 0xCAFEBABEU);
  CHECK(mem.Read<std::uint32_t>(0x00001000U) == 0xCAFEBABEU);
  // protect_zero page 0 is permanent and must NOT be cleared by ConsumeGuardPage.
  CHECK_FALSE(mem.ConsumeGuardPage(0x00000000U));
  CHECK(mem.shadow_page_table().LoadAddress(0x00000000U).IsGuard());
  CHECK(QueryHostCurrentProt(mem.TranslateVirtual(0x00000000U)) == VM_PROT_NONE);

  // 2. Dynamic 4 KiB PAGE_GUARD inside a 16 KiB host page at 0x40040000..0x40043FFF.
  constexpr std::uint32_t k_host_base = 0x40040000U;
  REQUIRE(mem.AllocateAt(k_host_base, 0x4000U, xello::memory::PageAccess::kReadWrite));
  mem.Write<std::uint32_t>(k_host_base + 0x0000U, 0x11111111U);
  mem.Write<std::uint32_t>(k_host_base + 0x1000U, 0x22222222U);
  mem.Write<std::uint32_t>(k_host_base + 0x2000U, 0x33333333U);
  mem.Write<std::uint32_t>(k_host_base + 0x3000U, 0x44444444U);

  const std::uint32_t k_rw_mask = HostProtMask(VM_PROT_READ) | HostProtMask(VM_PROT_WRITE);
  CHECK((HostProtMask(QueryHostCurrentProt(mem.TranslateVirtual(k_host_base))) & k_rw_mask) ==
        k_rw_mask);

  // Guard sub-page 1 (0x40041000..0x40041FFF): 16 KiB host page MUST drop to VM_PROT_NONE!
  REQUIRE(mem.SetGuardPage(k_host_base + 0x1000U, 0x1000U, /*guard=*/true));
  CHECK(mem.shadow_page_table().LoadAddress(k_host_base + 0x1000U).IsGuard());
  CHECK_FALSE(mem.shadow_page_table().LoadAddress(k_host_base + 0x0000U).IsGuard());
  CHECK(QueryHostCurrentProt(mem.TranslateVirtual(k_host_base)) == VM_PROT_NONE);

  // Host Read/Write/Copy/Fill on sibling sub-pages succeed cleanly through the RW alias!
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x0000U) == 0x11111111U);
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x2000U) == 0x33333333U);
  mem.Write<std::uint32_t>(k_host_base + 0x3000U, 0x99AABBCCU);
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x3000U) == 0x99AABBCCU);

  std::array<std::uint8_t, 8U> pat = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
  std::array<std::uint8_t, 8U> readback{};
  mem.CopyToGuest(k_host_base + 0x2010U, pat.data(), pat.size());
  mem.CopyFromGuest(readback.data(), k_host_base + 0x2010U, readback.size());
  CHECK(readback == pat);
  mem.FillGuest(k_host_base + 0x0020U, 0x5AU, 16U);
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x0020U) == 0x5A5A5A5AU);

  // Consuming the one-shot guard flag clears IsGuard() and restores host VM_PROT_READ|WRITE!
  REQUIRE(mem.ConsumeGuardPage(k_host_base + 0x1234U));
  CHECK_FALSE(mem.shadow_page_table().LoadAddress(k_host_base + 0x1000U).IsGuard());
  CHECK_FALSE(mem.ConsumeGuardPage(k_host_base + 0x1234U));  // One-shot: second consume is false!
  CHECK((HostProtMask(QueryHostCurrentProt(mem.TranslateVirtual(k_host_base))) & k_rw_mask) ==
        k_rw_mask);

  // All sibling writes performed while guarded are natively visible in virtual_membase_!
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x0020U) == 0x5A5A5A5AU);
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x1000U) == 0x22222222U);
  CHECK(mem.Read<std::uint32_t>(k_host_base + 0x3000U) == 0x99AABBCCU);
}
