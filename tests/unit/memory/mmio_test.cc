// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/mmio.h"

#include "xello/memory/memory.h"

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <unordered_map>

TEST_CASE("MmioRegistry routes Xenos GPU (0x7FC80000) and XMA (0x7FEA0000) MMIO ranges",
          "[memory][mmio]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  // MMIO window [0x7F000000, 0x7FFFFFFF] is excluded from VirtualHeap allocations.
  CHECK(mem.LookupHeap(xello::memory::xenos_gpu_mmio_base) == nullptr);
  CHECK(mem.LookupHeap(xello::memory::xma_mmio_base) == nullptr);
  CHECK(!mem.AllocateAt(xello::memory::xenos_gpu_mmio_base, 0x1000U,
                        xello::memory::PageAccess::kReadWrite));
  CHECK(!mem.AllocateAt(xello::memory::xma_mmio_base, 0x1000U,
                        xello::memory::PageAccess::kReadWrite));

  auto& mmio = mem.mmio_registry();
  CHECK(mmio.RangeCount() == 0U);
  CHECK(!mmio.MaybeMmioAddress(xello::memory::xenos_gpu_mmio_base));

  std::unordered_map<std::uint32_t, std::uint32_t> gpu_regs;
  std::unordered_map<std::uint32_t, std::uint32_t> xma_regs;

  REQUIRE(mmio.RegisterRange(
      xello::memory::xenos_gpu_mmio_base, xello::memory::xenos_gpu_mmio_size,
      [&gpu_regs](std::uint32_t addr) -> std::uint32_t {
        const auto it = gpu_regs.find(addr);
        return it != gpu_regs.end() ? it->second : 0xBAD00000U;
      },
      [&gpu_regs](std::uint32_t addr, std::uint32_t value) { gpu_regs[addr] = value; },
      "xenos_gpu"));

  REQUIRE(mmio.RegisterRange(
      xello::memory::xma_mmio_base, xello::memory::xma_mmio_size,
      [&xma_regs](std::uint32_t addr) -> std::uint32_t {
        const auto it = xma_regs.find(addr);
        return it != xma_regs.end() ? it->second : 0U;
      },
      [&xma_regs](std::uint32_t addr, std::uint32_t value) { xma_regs[addr] = value; },
      "xma_audio"));

  CHECK(mmio.RangeCount() == 2U);
  CHECK(mmio.IsMmioAddress(xello::memory::xenos_gpu_mmio_base));
  CHECK(mmio.IsMmioAddress(xello::memory::xma_mmio_base + 0x100U));
  CHECK(!mmio.IsMmioAddress(0x7F000000U));
  CHECK(!mmio.IsMmioAddress(0xA0000000U));

  // Reject invalid / overlapping registrations.
  CHECK(!mmio.RegisterRange(0x7FC80000U, 0U, {}, {}));
  CHECK(!mmio.RegisterRange(0xFFFF0000U, 0x20000U, {}, {}));
  CHECK(!mmio.RegisterRange(0x7FC81000U, 0x1000U, {}, {}));  // Overlaps Xenos GPU
  CHECK(!mmio.RegisterRange(0x7FE9F000U, 0x2000U, {}, {}));  // Partial overlap with XMA

  // End-to-end Memory::Write<uint32_t> / Memory::Read<uint32_t> dispatch into MMIO callbacks.
  constexpr std::uint32_t kCpRbWptr = xello::memory::xenos_gpu_mmio_base + 0x0714U;
  constexpr std::uint32_t kXmaKick = xello::memory::xma_mmio_base + 0x1800U;

  CHECK(mem.Read<std::uint32_t>(kCpRbWptr) == 0xBAD00000U);
  mem.Write<std::uint32_t>(kCpRbWptr, 0x00000040U);
  CHECK(mem.Read<std::uint32_t>(kCpRbWptr) == 0x00000040U);

  mem.Write<std::uint32_t>(kXmaKick, 0x00000001U);
  CHECK(mem.Read<std::uint32_t>(kXmaKick) == 0x00000001U);

  // Re-entrant callback safety: writing to a third MMIO range reads Xenos GPU & writes guest RAM.
  constexpr std::uint32_t kCustomMmio = 0x7FF00000U;
  REQUIRE(mmio.RegisterRange(
      kCustomMmio, 0x1000U,
      [&mem](std::uint32_t) -> std::uint32_t { return mem.Read<std::uint32_t>(kCpRbWptr); },
      [&mem](std::uint32_t, std::uint32_t val) { mem.Write<std::uint32_t>(0xA0002000U, val); },
      "reentrant_test"));

  CHECK(mem.Read<std::uint32_t>(kCustomMmio) == 0x00000040U);
  mem.Write<std::uint32_t>(kCustomMmio, 0x778899AAU);
  CHECK(mem.Read<std::uint32_t>(0xC0002000U) == 0x778899AAU);

  // Unregistering cleans up ranges cleanly.
  REQUIRE(mmio.UnregisterRange(kCustomMmio));
  CHECK(!mmio.UnregisterRange(kCustomMmio));
  CHECK(!mmio.IsMmioAddress(kCustomMmio));
  CHECK(mmio.RangeCount() == 2U);

  // Gap between Xenos GPU (0x7FC80000..0x7FC9FFFF) and XMA (0x7FEA0000..0x7FEAFFFF).
  constexpr std::uint32_t kGapAddr = 0x7FD50000U;
  std::uint32_t dummy = 0x12345678U;
  CHECK(!mmio.IsMmioAddress(kGapAddr));
  CHECK(!mmio.Read32(kGapAddr, &dummy));
  CHECK(!mmio.Write32(kGapAddr, 0x9999U));
  CHECK(!mmio.Read32(0x7F000000U, &dummy));
  CHECK(!mmio.Write32(0x7F000000U, 0x9999U));

  // Range with null callbacks returns 0 on Read32, no-ops on Write32, and handles null out_value.
  constexpr std::uint32_t kNullCbAddr = 0x7FF20000U;
  REQUIRE(mmio.RegisterRange(kNullCbAddr, 0x1000U, {}, {}, "null_callbacks"));
  CHECK(mmio.Read32(kNullCbAddr, &dummy));
  CHECK(dummy == 0U);
  CHECK(mmio.Read32(kNullCbAddr, nullptr));
  CHECK(mmio.Write32(kNullCbAddr, 0xDEADBEEFU));
  CHECK(mmio.MetadataBytes() >= sizeof(xello::memory::MmioRegistry));

  mmio.Clear();
  CHECK(mmio.RangeCount() == 0U);
  CHECK(!mmio.MaybeMmioAddress(kCpRbWptr));
}

TEST_CASE("MmioRegistry supports 8/16/32/64-bit BE lane synthesis and native typed ranges",
          "[memory][mmio][sprint5]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  auto& mmio = mem.mmio_registry();

  // 1. Standard 32-bit device range: verify 8/16/64-bit BE lane extract/RMW + cross-word 16b/64b.
  std::array<std::uint32_t, 4> regs{0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U};
  constexpr std::uint32_t kBase32 = 0x7FC81000U;
  REQUIRE(mmio.RegisterRange(
      kBase32, 16U,
      [&](std::uint32_t addr) -> std::uint32_t { return regs[((addr - kBase32) >> 2U) & 3U]; },
      [&](std::uint32_t addr, std::uint32_t val) { regs[((addr - kBase32) >> 2U) & 3U] = val; },
      "synth_lanes"));

  std::uint8_t b0 = 0U;
  std::uint8_t b3 = 0U;
  REQUIRE(mmio.Read8(kBase32 + 0U, &b0));
  REQUIRE(mmio.Read8(kBase32 + 3U, &b3));
  CHECK(b0 == 0x11U);
  CHECK(b3 == 0x44U);

  std::uint16_t h_mid = 0U;
  std::uint16_t h_cross = 0U;
  REQUIRE(mmio.Read16(kBase32 + 1U, &h_mid));
  REQUIRE(mmio.Read16(kBase32 + 3U, &h_cross));
  CHECK(h_mid == 0x2233U);
  CHECK(h_cross == 0x4455U);

  std::uint64_t q_aligned = 0ULL;
  std::uint64_t q_unaligned = 0ULL;
  REQUIRE(mmio.Read64(kBase32 + 0U, &q_aligned));
  REQUIRE(mmio.Read64(kBase32 + 2U, &q_unaligned));
  CHECK(q_aligned == 0x1122334455667788ULL);
  CHECK(q_unaligned == 0x33445566778899AAULL);

  REQUIRE(mmio.Write8(kBase32 + 1U, 0xFEU));
  CHECK(regs[0] == 0x11FE3344U);
  REQUIRE(mmio.Write16(kBase32 + 3U, 0xCAFEU));
  CHECK(regs[0] == 0x11FE33CAU);
  CHECK(regs[1] == 0xFE667788U);
  REQUIRE(mmio.Write64(kBase32 + 8U, 0x0102030405060708ULL));
  CHECK(regs[2] == 0x01020304U);
  CHECK(regs[3] == 0x05060708U);

  // 2. Native width-aware RegisterTypedRange dispatches exact byte_width (1/2/4/8) without 32b RMW.
  constexpr std::uint32_t kTypedBase = 0x7FEA2000U;
  std::uint32_t last_read_width = 0U;
  std::uint32_t last_write_width = 0U;
  std::uint64_t last_write_val = 0ULL;
  REQUIRE(mmio.RegisterTypedRange(
      kTypedBase, 0x100U,
      [&](std::uint32_t addr, std::uint32_t width) -> std::uint64_t {
        last_read_width = width;
        return 0xA1B2C3D4E5F60718ULL + (addr - kTypedBase);
      },
      [&](std::uint32_t /*addr*/, std::uint64_t val, std::uint32_t width) {
        last_write_width = width;
        last_write_val = val;
      },
      "typed_mmio"));
  CHECK(mmio.HasTypedCallbacks(kTypedBase));

  CHECK(mem.Read<std::uint8_t>(kTypedBase + 0U) == 0x18U);
  CHECK(last_read_width == 1U);
  CHECK(mem.Read<std::uint16_t>(kTypedBase + 0U) == 0x0718U);
  CHECK(last_read_width == 2U);
  CHECK(mem.Read<std::uint32_t>(kTypedBase + 0U) == 0xE5F60718U);
  CHECK(last_read_width == 4U);
  CHECK(mem.Read<std::uint64_t>(kTypedBase + 0U) == 0xA1B2C3D4E5F60718ULL);
  CHECK(last_read_width == 8U);

  mem.Write<std::uint8_t>(kTypedBase + 1U, 0x7AU);
  CHECK(last_write_width == 1U);
  CHECK(last_write_val == 0x7AU);
  mem.Write<std::uint16_t>(kTypedBase + 2U, 0xBEEFU);
  CHECK(last_write_width == 2U);
  CHECK(last_write_val == 0xBEEFU);
  mem.Write<std::uint64_t>(kTypedBase + 8U, 0xCAFEBABE12345678ULL);
  CHECK(last_write_width == 8U);
  CHECK(last_write_val == 0xCAFEBABE12345678ULL);
}

TEST_CASE("[P2-MEM-11] Non-typed MMIO Read32/Write32 align unaligned addresses to & ~3U",
          "[memory][mmio][sprint13]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  auto& mmio = mem.mmio_registry();

  constexpr std::uint32_t kBase = 0x7FC82000U;
  std::uint32_t last_read_addr = 0U;
  std::uint32_t last_write_addr = 0U;
  std::uint32_t reg_value = 0x11223344U;

  REQUIRE(mmio.RegisterRange(
      kBase, 0x100U,
      [&](std::uint32_t addr) -> std::uint32_t {
        last_read_addr = addr;
        return reg_value;
      },
      [&](std::uint32_t addr, std::uint32_t val) {
        last_write_addr = addr;
        reg_value = val;
      },
      "align32_mmio"));

  for (const std::uint32_t off : {0U, 1U, 2U, 3U}) {
    const std::uint32_t unaligned = kBase + 0x10U + off;
    const std::uint32_t aligned = kBase + 0x10U;
    std::uint32_t out = 0U;
    REQUIRE(mmio.Read32(unaligned, &out));
    CHECK(last_read_addr == aligned);
    CHECK(out == reg_value);

    const std::uint32_t written = 0xA0B0C0D0U + off;
    REQUIRE(mmio.Write32(unaligned, written));
    CHECK(last_write_addr == aligned);
    CHECK(reg_value == written);
  }
}
