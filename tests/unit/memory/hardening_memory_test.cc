// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/dirty_tracker.h"
#include "xello/memory/guest_allocator.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

TEST_CASE("GuestAllocator out-of-band metadata survives guest 0x00/0xFF fills and zero-touch init",
          "[memory][hardening][c9]") {
  constexpr std::size_t pool_size = 256U * 1024U;
  constexpr std::uint32_t guest_base = 0x88000000U;
  alignas(64) std::vector<std::uint8_t> guest_ram(pool_size, 0x5AU);

  xello::memory::GuestAllocator allocator;
  REQUIRE(allocator.Initialize(guest_base, guest_ram.data(), pool_size));
  CHECK(allocator.CheckIntegrity());

  // Out-of-band invariant: Initialize must NEVER write a single byte into guest RAM.
  for (const std::uint8_t byte : guest_ram) {
    REQUIRE(byte == 0x5AU);
  }

  const std::uint32_t a = allocator.Allocate(4096U, 64U);
  const std::uint32_t b = allocator.Allocate(8192U, 256U);
  const std::uint32_t c = allocator.Allocate(4096U, 64U);
  REQUIRE(a != 0U);
  REQUIRE(b != 0U);
  REQUIRE(c != 0U);

  // Allocate must also NEVER mutate guest RAM.
  for (const std::uint8_t byte : guest_ram) {
    REQUIRE(byte == 0x5AU);
  }

  // Simulate hostile/buggy guest zero-filling every byte of allocated blocks AND adjacent RAM.
  std::memset(guest_ram.data(), 0x00, guest_ram.size());
  CHECK(allocator.CheckIntegrity());
  CHECK(allocator.Free(b));
  CHECK(allocator.CheckIntegrity());

  const std::uint32_t d = allocator.Allocate(4096U, 128U);
  REQUIRE(d != 0U);
  CHECK((d % 128U) == 0U);

  // Simulate hostile/buggy guest 0xFF-filling every byte of the pool.
  std::memset(guest_ram.data(), 0xFF, guest_ram.size());
  CHECK(allocator.CheckIntegrity());

  CHECK(allocator.Free(a));
  CHECK(allocator.Free(c));
  CHECK(allocator.Free(d));
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.AllocationCount() == 0U);
  CHECK(allocator.CheckIntegrity());

  // Full coalesced pool must remain completely usable for a single max-size allocation.
  const std::uint32_t full = allocator.Allocate(pool_size, 16U);
  REQUIRE(full == guest_base);
  CHECK(allocator.UsedBytes() == pool_size);
  CHECK(allocator.Free(full));
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.CheckIntegrity());
}

TEST_CASE("GuestAllocator native 64 KiB alignment, wraparound safety, and invalid Free rejection",
          "[memory][hardening][c9]") {
  // Backing is intentionally offset by 16 KiB so host_base % 64 KiB != guest_base % 64 KiB.
  constexpr std::size_t align_64k = 64U * 1024U;
  constexpr std::size_t pool_size = 4U * align_64k;  // 256 KiB
  constexpr std::uint32_t guest_base = 0x88000000U;
  alignas(65536) std::vector<std::uint8_t> raw_backing(pool_size + 0x4000U, 0U);

  xello::memory::GuestAllocator allocator;
  REQUIRE(allocator.Initialize(guest_base, raw_backing.data() + 0x4000U, pool_size));
  CHECK(allocator.PoolSize() == pool_size);
  CHECK(allocator.GuestBase() == guest_base);

  // Four 64 KiB allocations with 64 KiB alignment must fit with ZERO padding waste.
  std::array<std::uint32_t, 4> blocks{};
  for (std::uint32_t& block : blocks) {
    block = allocator.Allocate(align_64k, align_64k);
    REQUIRE(block != 0U);
    CHECK((block % align_64k) == 0U);
  }
  CHECK(allocator.UsedBytes() == pool_size);
  CHECK(allocator.AllocationCount() == 4U);
  CHECK(allocator.Allocate(16U, 16U) == 0U);

  // Free invalid, interior, out-of-range, and double-freed addresses cleanly.
  CHECK_FALSE(allocator.Free(0U));
  CHECK_FALSE(allocator.Free(blocks[0] + 16U));      // Interior address
  CHECK_FALSE(allocator.Free(blocks[1] + 0x1000U));  // Interior address
  CHECK_FALSE(allocator.Free(guest_base - 0x1000U));
  CHECK_FALSE(allocator.Free(guest_base + static_cast<std::uint32_t>(pool_size)));
  CHECK(allocator.AllocationCount() == 4U);
  CHECK(allocator.CheckIntegrity());

  // Free middle two blocks and verify double-free rejection + coalesced 128 KiB 64 KiB-aligned
  // re-allocation.
  CHECK(allocator.Free(blocks[1]));
  CHECK_FALSE(allocator.Free(blocks[1]));  // Double-free rejected
  CHECK(allocator.Free(blocks[2]));
  CHECK_FALSE(allocator.Free(blocks[2]));  // Double-free rejected
  CHECK(allocator.CheckIntegrity());

  const std::uint32_t merged = allocator.Allocate(2U * align_64k, align_64k);
  REQUIRE(merged != 0U);
  CHECK((merged % align_64k) == 0U);
  CHECK(allocator.Free(merged));
  CHECK(allocator.Free(blocks[0]));
  CHECK(allocator.Free(blocks[3]));
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.CheckIntegrity());

  // Near-4 GiB wraparound check: 0xFFFF0000 + 64 KiB = 4 GiB; requesting 128 KiB alignment must
  // NOT wrap uint32_t to 0x00000000.
  xello::memory::GuestAllocator high_alloc;
  REQUIRE(high_alloc.Initialize(0xFFFF0000U, raw_backing.data(), align_64k));
  CHECK(high_alloc.Allocate(0x1000U, 2U * align_64k) == 0U);
  const std::uint32_t ok_high = high_alloc.Allocate(0x1000U, align_64k);
  REQUIRE(ok_high == 0xFFFF0000U);
  CHECK(high_alloc.Free(ok_high));
  CHECK(high_alloc.CheckIntegrity());
}

TEST_CASE("ShadowPageTable UpdateEntry CAS eliminates concurrent Protect vs MarkTranslatedCode",
          "[memory][hardening][c10]") {
  xello::memory::Memory mem;
  REQUIRE(
      mem.Initialize(xello::memory::MemoryConfig{.protect_zero = true, .scribble_heap = false}));

  // 1. VirtualHeap::Protect vs concurrent MarkTranslatedCode / ClearTranslatedCode / MixedFlags.
  constexpr std::uint32_t virt_addr = 0x82040000U;
  constexpr std::uint32_t code_hash = 0x5A3C19U;
  REQUIRE(mem.AllocateAt(virt_addr, 0x4000U, xello::memory::PageAccess::kReadWrite));

  std::atomic<bool> start{false};
  std::atomic<bool> stop{false};
  std::atomic<std::uint64_t> lost_alloc_bits{0U};

  std::thread protect_thread([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (int i = 0; i < 4000; ++i) {
      const auto access = (i % 2 == 0) ? xello::memory::PageAccess::kExecuteRead
                                       : xello::memory::PageAccess::kReadWrite;
      REQUIRE(mem.Protect(virt_addr, 0x4000U, access));
    }
    stop.store(true, std::memory_order_release);
  });

  std::thread jit_thread([&]() {
    while (!start.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    auto& table = mem.shadow_page_table();
    while (!stop.load(std::memory_order_acquire)) {
      table.MarkTranslatedCode(virt_addr, 0x1000U, code_hash);
      if (!table.LoadAddress(virt_addr).IsAllocated()) {
        lost_alloc_bits.fetch_add(1U, std::memory_order_relaxed);
      }
      table.UpdateHostPage16KMixedFlags(virt_addr);
    }
    // Leave translated code definitively marked on exit.
    table.MarkTranslatedCode(virt_addr, 0x1000U, code_hash);
  });

  start.store(true, std::memory_order_release);
  protect_thread.join();
  jit_thread.join();

  // Final Protect must preserve translated code & hash bits atomically.
  REQUIRE(mem.Protect(virt_addr, 0x4000U, xello::memory::PageAccess::kExecuteRead));
  const auto final_virt = mem.shadow_page_table().LoadAddress(virt_addr);
  CHECK(lost_alloc_bits.load() == 0U);
  CHECK(final_virt.IsAllocated());
  CHECK(final_virt.Access() == xello::memory::PageAccess::kExecuteRead);
  CHECK(final_virt.HasTranslatedCode());
  CHECK(final_virt.CodeHash24() == code_hash);

  // 2. PhysicalHeap::Protect vs concurrent MarkTranslatedCode on distinct mirrors (0xA & 0xC).
  const std::uint32_t phys_a =
      mem.AllocatePhysical(0x4000U, 0x4000U, xello::memory::PageAccess::kReadWrite,
                           xello::memory::PhysicalMirror::kMirror64K);
  REQUIRE(phys_a >= 0xA0000000U);
  const std::uint32_t phys_raw = xello::memory::Memory::PhysicalMirrorToPhysical(phys_a);
  const std::uint32_t phys_c = xello::memory::Memory::PhysicalToVirtualMirror(
      phys_raw, xello::memory::PhysicalMirror::kMirror16M);
  const std::uint32_t phys_e = xello::memory::Memory::PhysicalToVirtualMirror(
      phys_raw, xello::memory::PhysicalMirror::kMirror4K);

  constexpr std::uint32_t hash_a = 0x112233U;
  constexpr std::uint32_t hash_c = 0x445566U;
  mem.shadow_page_table().MarkTranslatedCode(phys_a, 0x1000U, hash_a);
  mem.shadow_page_table().MarkTranslatedCode(phys_c, 0x1000U, hash_c);

  std::atomic<bool> phys_stop{false};
  std::thread phys_protect([&]() {
    for (int i = 0; i < 4000; ++i) {
      const auto access = (i % 2 == 0) ? xello::memory::PageAccess::kReadOnly
                                       : xello::memory::PageAccess::kExecuteRead;
      REQUIRE(mem.Protect(phys_a, 0x4000U, access));
    }
    phys_stop.store(true, std::memory_order_release);
  });
  std::thread phys_jit([&]() {
    auto& table = mem.shadow_page_table();
    while (!phys_stop.load(std::memory_order_acquire)) {
      table.MarkTranslatedCode(phys_a, 0x1000U, hash_a);
      table.MarkTranslatedCode(phys_c, 0x1000U, hash_c);
    }
  });
  phys_protect.join();
  phys_jit.join();

  REQUIRE(mem.Protect(phys_a, 0x4000U, xello::memory::PageAccess::kReadOnly));
  const auto entry_a = mem.shadow_page_table().LoadAddress(phys_a);
  const auto entry_c = mem.shadow_page_table().LoadAddress(phys_c);
  const auto entry_e = mem.shadow_page_table().LoadAddress(phys_e);
  CHECK(entry_a.Access() == xello::memory::PageAccess::kReadOnly);
  CHECK(entry_c.Access() == xello::memory::PageAccess::kReadOnly);
  CHECK(entry_e.Access() == xello::memory::PageAccess::kReadOnly);
  CHECK(entry_a.HasTranslatedCode());
  CHECK(entry_a.CodeHash24() == hash_a);
  CHECK(entry_c.HasTranslatedCode());
  CHECK(entry_c.CodeHash24() == hash_c);

  // 3. Direct UpdateEntry conditional abort and disjoint-bit concurrent stress.
  xello::memory::ShadowPageTable table;
  constexpr std::uint32_t page = 42U;
  xello::memory::ShadowPageEntry init{};
  init.SetAllocated(true);
  init.SetAccess(xello::memory::PageAccess::kReadWrite);
  table.Store(page, init);

  const auto prev_aborted =
      table.UpdateEntry(page, [](xello::memory::ShadowPageEntry& entry) noexcept -> bool {
        entry.SetGuard(true);
        return false;  // Abort write
      });
  CHECK(prev_aborted.IsAllocated());
  CHECK_FALSE(table.Load(page).IsGuard());

  std::thread t_guard([&]() {
    for (std::uint32_t i = 0U; i < 10000U; ++i) {
      (void)table.UpdateEntry(page, [i](xello::memory::ShadowPageEntry& entry) noexcept {
        entry.SetGuard((i & 1U) == 0U);
      });
    }
    (void)table.UpdateEntry(
        page, [](xello::memory::ShadowPageEntry& entry) noexcept { entry.SetGuard(true); });
  });
  std::thread t_dirty([&]() {
    for (std::uint32_t i = 0U; i < 10000U; ++i) {
      (void)table.UpdateEntry(page, [i](xello::memory::ShadowPageEntry& entry) noexcept {
        entry.SetCodeDirty((i & 1U) == 0U);
      });
    }
    (void)table.UpdateEntry(
        page, [](xello::memory::ShadowPageEntry& entry) noexcept { entry.SetCodeDirty(true); });
  });
  std::thread t_hash([&]() {
    for (std::uint32_t i = 1U; i <= 10000U; ++i) {
      (void)table.UpdateEntry(
          page, [i](xello::memory::ShadowPageEntry& entry) noexcept { entry.SetCodeHash24(i); });
    }
  });
  t_guard.join();
  t_dirty.join();
  t_hash.join();

  const auto final_direct = table.Load(page);
  CHECK(final_direct.IsAllocated());
  CHECK(final_direct.Access() == xello::memory::PageAccess::kReadWrite);
  CHECK(final_direct.IsGuard());
  CHECK(final_direct.IsCodeDirty());
  CHECK(final_direct.CodeHash24() == 10000U);
}

TEST_CASE("MmioRegistry packed atomic bounds and lifetime-safe UnregisterRange teardown",
          "[memory][hardening][h7]") {
  // 1. Concurrent bounds expansion/contraction must NEVER cause MaybeMmioAddress to miss an
  //    already-registered range.
  xello::memory::MmioRegistry mmio;
  constexpr std::uint32_t base1 = 0x7FC80000U;
  constexpr std::uint32_t base2 = 0x7FEA0000U;
  constexpr std::uint32_t base3 = 0x7F100000U;

  REQUIRE(mmio.RegisterRange(
      base1, 0x10000U, [](std::uint32_t) -> std::uint32_t { return 0x11111111U; }, {}, "gpu"));

  std::atomic<bool> done{false};
  std::atomic<std::uint64_t> missed_base1{0U};

  std::vector<std::thread> readers;
  readers.reserve(4U);
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&]() {
      while (!done.load(std::memory_order_acquire)) {
        if (!mmio.MaybeMmioAddress(base1 + 0x100U)) {
          missed_base1.fetch_add(1U, std::memory_order_relaxed);
        }
        std::uint32_t val = 0U;
        if (!mmio.Read32(base1 + 0x100U, &val) || val != 0x11111111U) {
          missed_base1.fetch_add(1U, std::memory_order_relaxed);
        }
      }
    });
  }

  for (int i = 0; i < 400; ++i) {
    REQUIRE(mmio.RegisterRange(
        base2, 0x10000U, [](std::uint32_t) -> std::uint32_t { return 0x22222222U; }, {}, "xma"));
    REQUIRE(mmio.RegisterRange(
        base3, 0x10000U, [](std::uint32_t) -> std::uint32_t { return 0x33333333U; }, {}, "low"));
    CHECK(mmio.MaybeMmioAddress(base2));
    CHECK(mmio.MaybeMmioAddress(base3));
    REQUIRE(mmio.UnregisterRange(base3));
    REQUIRE(mmio.UnregisterRange(base2));
  }
  done.store(true, std::memory_order_release);
  for (auto& reader : readers) {
    reader.join();
  }
  CHECK(missed_base1.load() == 0U);

  // 2. UnregisterRange + immediate device teardown must wait for in-flight callbacks (zero UAF).
  struct FakeDevice {
    std::atomic<bool> destroyed{false};
    std::uint32_t magic = 0xCAFEBABEU;
  };

  for (int iter = 0; iter < 50; ++iter) {
    auto device = std::make_unique<FakeDevice>();
    FakeDevice* raw_device = device.get();
    std::atomic<bool> callback_entered{false};
    std::atomic<bool> saw_destroyed{false};

    REQUIRE(mmio.RegisterRange(
        base2, 0x1000U,
        [raw_device, &callback_entered, &saw_destroyed](std::uint32_t) -> std::uint32_t {
          callback_entered.store(true, std::memory_order_release);
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          if (raw_device->destroyed.load(std::memory_order_acquire)) {
            saw_destroyed.store(true, std::memory_order_relaxed);
          }
          return raw_device->magic;
        },
        {}, "teardown_test"));

    std::uint32_t read_val = 0U;
    bool read_ok = false;
    std::thread reader([&]() { read_ok = mmio.Read32(base2, &read_val); });

    while (!callback_entered.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    // UnregisterRange must block until the in-flight callback returns, so destroying device
    // immediately afterward cannot UAF.
    REQUIRE(mmio.UnregisterRange(base2));
    device->destroyed.store(true, std::memory_order_release);
    device.reset();

    reader.join();
    REQUIRE(read_ok);
    CHECK(read_val == 0xCAFEBABEU);
    CHECK_FALSE(saw_destroyed.load());
  }

  // 3. Re-entrant self-unregister inside a callback must not deadlock, and lifetime_token stays
  //    alive for the duration of the callback.
  auto token = std::make_shared<std::atomic<bool>>(true);
  std::weak_ptr<std::atomic<bool>> weak_token = token;
  bool token_alive_after_self_unreg = false;
  REQUIRE(mmio.RegisterRange(
      base3, 0x1000U, {},
      [&mmio, weak_token, &token_alive_after_self_unreg](std::uint32_t, std::uint32_t) {
        CHECK(mmio.UnregisterRange(base3));
        token_alive_after_self_unreg = !weak_token.expired();
      },
      "self_unreg", token));
  token.reset();
  REQUIRE(mmio.Write32(base3, 1U));
  CHECK(token_alive_after_self_unreg);
  CHECK(weak_token.expired());
}

TEST_CASE("Memory Write and Copy/Fill handle cross-mirror boundaries and 0xE wrap dirty marks",
          "[memory][hardening][c6]") {
  xello::memory::Memory mem;
  REQUIRE(
      mem.Initialize(xello::memory::MemoryConfig{.protect_zero = true, .scribble_heap = false}));
  auto& tracker = mem.dirty_tracker();

  // 1. Unaligned 8-byte Write spanning 0xBFFFFFFC..0xC0000003 marks BOTH page 131071 and page 0.
  tracker.ResetAllClean();
  constexpr std::uint64_t cross_bc = 0x1122334455667788ULL;
  mem.Write<std::uint64_t>(0xBFFFFFFCU, cross_bc);
  CHECK(tracker.IsPageDirty(xello::memory::physical_page_count_4k - 1U));
  CHECK(tracker.IsPageDirty(0U));
  CHECK(mem.Read<std::uint64_t>(0xBFFFFFFCU) == cross_bc);

  // 2. Unaligned 8-byte Write spanning 0xDFFFFFFC..0xE0000003 writes phys 0x1FFFFFFC and 0x1000
  //    (NOT phys 0x0) and marks BOTH page 131071 and page 1 dirty.
  tracker.ResetAllClean();
  constexpr std::uint64_t cross_de = 0xAABBCCDDEEFF0011ULL;
  mem.Write<std::uint64_t>(0xDFFFFFFCU, cross_de);
  CHECK(tracker.IsPageDirty(xello::memory::physical_page_count_4k - 1U));
  CHECK(tracker.IsPageDirty(1U));
  CHECK_FALSE(tracker.IsPageDirty(0U));
  CHECK(mem.Read<std::uint64_t>(0xDFFFFFFCU) == cross_de);
  CHECK(mem.Read<std::uint32_t>(0xC0000000U + 0x1FFFFFFCU) == 0xAABBCCDDU);
  CHECK(mem.Read<std::uint32_t>(0xA0001000U) == 0xEEFF0011U);

  // 3. CopyToGuest spanning < 0xA0000000 into >= 0xA0000000 marks physical page 0 dirty.
  REQUIRE(mem.AllocateAt(0x9FFFF000U, 0x1000U, xello::memory::PageAccess::kReadWrite));
  tracker.ResetAllClean();
  std::array<std::uint8_t, 0x1000U> cross_va{};
  for (std::size_t i = 0U; i < cross_va.size(); ++i) {
    cross_va[i] = static_cast<std::uint8_t>((i * 13U + 5U) & 0xFFU);
  }
  mem.CopyToGuest(0x9FFFF800U, cross_va.data(), cross_va.size());
  CHECK(tracker.IsPageDirty(0U));
  std::array<std::uint8_t, 0x1000U> readback_va{};
  mem.CopyFromGuest(readback_va.data(), 0x9FFFF800U, readback_va.size());
  CHECK(readback_va == cross_va);

  // 4. CopyToGuest / CopyFromGuest / FillGuest spanning 0xDFFFF000 -> 0xE0000000 maps the 0xE
  //    half to physical 0x00001000 (page 1), NOT physical 0x00000000 (page 0).
  tracker.ResetAllClean();
  std::array<std::uint8_t, 0x2000U> cross_de_buf{};
  for (std::size_t i = 0U; i < cross_de_buf.size(); ++i) {
    cross_de_buf[i] = static_cast<std::uint8_t>((i * 23U + 3U) & 0xFFU);
  }
  mem.CopyToGuest(0xDFFFF000U, cross_de_buf.data(), cross_de_buf.size());
  CHECK(tracker.IsPageDirty(xello::memory::physical_page_count_4k - 1U));
  CHECK(tracker.IsPageDirty(1U));
  CHECK_FALSE(tracker.IsPageDirty(0U));
  CHECK(std::memcmp(mem.physical_ram_backing_rw() + 0x1FFFF000U, cross_de_buf.data(), 0x1000U) ==
        0);
  CHECK(std::memcmp(mem.physical_ram_backing_rw() + 0x1000U, cross_de_buf.data() + 0x1000U,
                    0x1000U) == 0);
  std::array<std::uint8_t, 0x2000U> readback_de{};
  mem.CopyFromGuest(readback_de.data(), 0xDFFFF000U, readback_de.size());
  CHECK(readback_de == cross_de_buf);

  tracker.ResetAllClean();
  mem.FillGuest(0xDFFFF800U, 0x7EU, 0x1000U);
  CHECK(tracker.IsPageDirty(xello::memory::physical_page_count_4k - 1U));
  CHECK(tracker.IsPageDirty(1U));
  CHECK_FALSE(tracker.IsPageDirty(0U));
  CHECK(mem.physical_ram_backing_rw()[0x1FFFF800U] == 0x7EU);
  CHECK(mem.physical_ram_backing_rw()[0x1000U] == 0x7EU);
}
