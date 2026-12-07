// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/guest_allocator.h"

#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

TEST_CASE("GuestAllocator TLSF handles alignments, Memory integration, and 10k-op random stress",
          "[memory][tlsf]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  constexpr std::uint32_t kPoolSize = 4U * 1024U * 1024U;  // 4 MiB guest shim heap
  const std::uint32_t pool_base =
      mem.AllocateVirtual(kPoolSize, 0x10000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(pool_base != 0U);

  xello::memory::GuestAllocator allocator;
  REQUIRE(allocator.Initialize(mem, pool_base, kPoolSize));
  CHECK(allocator.IsInitialized());
  CHECK(allocator.GuestBase() == pool_base);
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.PeakBytes() == 0U);
  CHECK(allocator.CheckIntegrity());

  // Verify explicit power-of-2 alignments up to 16 KiB.
  constexpr std::array<std::size_t, 8> kAlignments{8U, 16U, 32U, 64U, 128U, 256U, 4096U, 16384U};
  std::vector<std::uint32_t> aligned_ptrs;
  for (const std::size_t align : kAlignments) {
    const std::uint32_t addr = allocator.Allocate(137U, align);
    REQUIRE(addr != 0U);
    CHECK((addr % align) == 0U);
    CHECK(addr >= pool_base);
    CHECK(addr + 137U <= pool_base + kPoolSize);
    aligned_ptrs.push_back(addr);
  }
  CHECK(allocator.CheckIntegrity());
  for (const std::uint32_t addr : aligned_ptrs) {
    allocator.Free(addr);
  }
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.AllocationCount() == 0U);
  CHECK(allocator.CheckIntegrity());

  // 10,000-op deterministic randomized alloc/free stress test with overlap & byte-pattern checks.
  struct LiveBlock {
    std::uint32_t guest_addr = 0U;
    std::uint32_t size = 0U;
    std::uint8_t tag = 0U;
  };

  std::vector<LiveBlock> live;
  live.reserve(512U);
  std::mt19937 rng(0x584D4554U);  // "XMET"
  std::uniform_int_distribution<std::uint32_t> size_dist(16U, 16384U);
  std::uniform_int_distribution<std::size_t> align_idx_dist(0U, 6U);  // 8..4096
  std::uniform_int_distribution<int> op_dist(0, 99);

  std::size_t successful_allocs = 0U;
  std::size_t successful_frees = 0U;

  for (std::uint32_t op = 0U; op < 10000U; ++op) {
    const bool do_alloc = live.empty() || (live.size() < 128U && op_dist(rng) < 58);
    if (do_alloc) {
      const std::uint32_t size = size_dist(rng);
      const std::size_t align = kAlignments[align_idx_dist(rng)];
      const std::uint32_t addr = allocator.Allocate(size, align);
      if (addr != 0U) {
        REQUIRE((addr % align) == 0U);
        REQUIRE(addr >= pool_base);
        REQUIRE(addr + size <= pool_base + kPoolSize);

        const auto tag = static_cast<std::uint8_t>((op & 0xFEU) | 1U);
        // Stamp first and last bytes to catch any overlap or corruption.
        std::uint8_t* host_ptr = mem.TranslateVirtual(addr);
        host_ptr[0] = tag;
        host_ptr[size - 1U] = static_cast<std::uint8_t>(~tag);
        live.push_back(LiveBlock{.guest_addr = addr, .size = size, .tag = tag});
        ++successful_allocs;
      }
    } else {
      const std::size_t idx = rng() % live.size();
      const LiveBlock block = live[idx];
      const std::uint8_t* host_ptr = mem.TranslateVirtual(block.guest_addr);
      REQUIRE(host_ptr[0] == block.tag);
      REQUIRE(host_ptr[block.size - 1U] == static_cast<std::uint8_t>(~block.tag));
      allocator.Free(block.guest_addr);
      live[idx] = live.back();
      live.pop_back();
      ++successful_frees;
    }

    if ((op & 1023U) == 0U) {
      CHECK(allocator.UsedBytes() <= allocator.PeakBytes());
      CHECK(allocator.CheckIntegrity());
    }
  }

  for (const auto& block : live) {
    const std::uint8_t* host_ptr = mem.TranslateVirtual(block.guest_addr);
    CHECK(host_ptr[0] == block.tag);
    CHECK(host_ptr[block.size - 1U] == static_cast<std::uint8_t>(~block.tag));
    allocator.Free(block.guest_addr);
    ++successful_frees;
  }
  live.clear();

  CHECK(successful_allocs > 4000U);
  CHECK(successful_allocs == successful_frees);
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.PeakBytes() > 0U);
  CHECK(allocator.AllocationCount() == 0U);
  CHECK(allocator.CheckIntegrity());

  // Free(0) and invalid out-of-range frees must be safe no-ops.
  allocator.Free(0U);
  allocator.Free(0x1000U);
  CHECK(allocator.CheckIntegrity());
}

TEST_CASE("GuestAllocator handles misaligned host base and concurrent threads safely",
          "[memory][tlsf]") {
  // Intentionally pass an unaligned host pointer (+16 bytes from 4 KiB boundary) with a 4 KiB
  // aligned guest base to exercise the misaligned-base alignment fallback.
  alignas(4096) std::vector<std::uint8_t> backing(1024U * 1024U + 64U, 0U);
  xello::memory::GuestAllocator allocator;
  REQUIRE(allocator.Initialize(0x88000000U, backing.data() + 16U, 1024U * 1024U));

  const std::uint32_t aligned_4k = allocator.Allocate(512U, 4096U);
  REQUIRE(aligned_4k != 0U);
  CHECK((aligned_4k % 4096U) == 0U);
  allocator.Free(aligned_4k);
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.CheckIntegrity());

  // 4-thread concurrent alloc/free safety test.
  constexpr std::size_t kThreads = 4U;
  std::atomic<std::size_t> alignment_failures{0U};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (std::size_t t = 0U; t < kThreads; ++t) {
    workers.emplace_back([&allocator, &alignment_failures, t]() {
      std::vector<std::uint32_t> ptrs;
      ptrs.reserve(64U);
      for (std::size_t i = 0U; i < 500U; ++i) {
        const std::size_t size = 64U + ((i * 31U + t * 17U) % 1024U);
        const std::uint32_t addr = allocator.Allocate(size, 64U);
        if (addr != 0U) {
          if ((addr % 64U) != 0U) {
            alignment_failures.fetch_add(1U, std::memory_order_relaxed);
          }
          ptrs.push_back(addr);
        }
        if (ptrs.size() >= 32U) {
          allocator.Free(ptrs.back());
          ptrs.pop_back();
        }
      }
      for (const std::uint32_t addr : ptrs) {
        allocator.Free(addr);
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  CHECK(alignment_failures.load() == 0U);
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.AllocationCount() == 0U);
  CHECK(allocator.CheckIntegrity());
}

TEST_CASE("GuestAllocator edge, error, exhaustion, physical dirty, and reinit paths",
          "[memory][tlsf]") {
  // 1. Uninitialized state.
  xello::memory::GuestAllocator alloc;
  CHECK(!alloc.IsInitialized());
  CHECK(!alloc.CheckIntegrity());
  CHECK(alloc.Allocate(64U, 16U) == 0U);
  alloc.Free(0x80000000U);  // Safe no-op
  CHECK(alloc.UsedBytes() == 0U);
  CHECK(alloc.PeakBytes() == 0U);
  CHECK(alloc.AllocationCount() == 0U);
  CHECK(alloc.MetadataBytes() >= sizeof(xello::memory::GuestAllocator));

  // 2. Initialize failure cases.
  alignas(16) std::array<std::uint8_t, 4096> small_buf{};
  CHECK(!alloc.Initialize(0x80000000U, nullptr, small_buf.size()));
  CHECK(!alloc.Initialize(0x80000000U, small_buf.data(), 16U));
  CHECK(!alloc.Initialize(0xFFFFF800U, small_buf.data(), small_buf.size()));
  // Unaligned host pointer with tiny size where lead_pad leaves insufficient pool bytes.
  CHECK(!alloc.Initialize(0x80000000U, small_buf.data() + 3U, 40U));

  xello::memory::Memory uninit_mem;
  CHECK(!alloc.Initialize(uninit_mem, 0x80000000U, 4096U));

  // Unaligned host pointer (+3 bytes) with adequate pool size aligns up cleanly.
  REQUIRE(alloc.Initialize(0x80000000U, small_buf.data() + 3U, small_buf.size() - 3U));
  CHECK(alloc.IsInitialized());
  CHECK(alloc.GuestBase() > 0x80000000U);
  CHECK(alloc.PoolSize() > 0U);
  CHECK(alloc.MetadataBytes() > sizeof(xello::memory::GuestAllocator));

  // Invalid Allocate arguments (size == 0, non-power-of-two alignment, alignment == 0).
  CHECK(alloc.Allocate(0U, 16U) == 0U);
  CHECK(alloc.Allocate(64U, 24U) == 0U);
  const std::uint32_t default_align_ptr = alloc.Allocate(64U, 0U);
  REQUIRE(default_align_ptr != 0U);
  alloc.Free(default_align_ptr);

  // Exhaust small pool on both fast path and misaligned fallback path.
  CHECK(alloc.Allocate(8192U, 16U) == 0U);
  CHECK(alloc.Allocate(8192U, 1024U) == 0U);
  CHECK(alloc.Allocate(64U, 8192U) == 0U);
  std::vector<std::uint32_t> filled;
  while (true) {
    const std::uint32_t p = alloc.Allocate(512U, 16U);
    if (p == 0U) {
      break;
    }
    filled.push_back(p);
  }
  CHECK(!filled.empty());
  // Misaligned fallback exhaustion when pool is full.
  CHECK(alloc.Allocate(256U, 512U) == 0U);
  for (const std::uint32_t p : filled) {
    alloc.Free(p);
  }
  CHECK(alloc.UsedBytes() == 0U);
  CHECK(alloc.CheckIntegrity());

  // 3. Re-initialize over a physical mirror inside Memory and verify dirty tracking.
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  CHECK(!alloc.Initialize(mem, 0xA0000000U, 0U));
  CHECK(!alloc.Initialize(mem, 0xFFFFF800U, 0x1000U));

  const std::uint32_t phys_pool =
      mem.AllocatePhysical(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite,
                           xello::memory::PhysicalMirror::kMirror64K);
  REQUIRE(phys_pool >= 0xA0000000U);
  REQUIRE(alloc.Initialize(mem, phys_pool, 0x10000U));  // Re-init destroys previous TLSF cleanly!

  mem.dirty_tracker().ResetAllClean();
  const std::uint32_t phys_blk = alloc.Allocate(256U, 64U);
  REQUIRE(phys_blk != 0U);
  CHECK((phys_blk % 64U) == 0U);
  const std::uint32_t phys_addr = xello::memory::Memory::PhysicalMirrorToPhysical(phys_blk);
  CHECK(mem.dirty_tracker().HasDirtyPagesInRange(phys_addr, 256U));

  alloc.Free(phys_blk);
  alloc.Shutdown();
  CHECK(!alloc.IsInitialized());
}

TEST_CASE("GuestAllocator P3-ARCH-12: O(1) TLSF multi-slab growth, coalescing, and bin boundaries",
          "[memory][tlsf][p3-arch-12]") {
  constexpr std::size_t k_pool_size = 2U * 1024U * 1024U;  // 2 MiB
  constexpr std::uint32_t k_guest_base = 0x89000000U;
  alignas(65536) std::vector<std::uint8_t> guest_ram(k_pool_size, 0xA5U);

  xello::memory::GuestAllocator allocator;
  REQUIRE(allocator.Initialize(k_guest_base, guest_ram.data(), k_pool_size));
  const std::size_t initial_meta = allocator.MetadataBytes();
  CHECK(allocator.CheckIntegrity());

  // 1. Force multiple host third_party/tlsf metadata slabs (>1,600 concurrent live allocations)
  //    and verify zero-touch guest RAM + full CheckIntegrity() (including tlsf_check/pool).
  constexpr std::size_t k_many_blocks = 1600U;
  std::vector<std::uint32_t> blocks;
  blocks.reserve(k_many_blocks);
  for (std::size_t i = 0U; i < k_many_blocks; ++i) {
    const std::size_t sz =
        (i % 4U == 0U) ? 16U : ((i % 4U == 1U) ? 496U : ((i % 4U == 2U) ? 512U : 528U));
    const std::uint32_t addr = allocator.Allocate(sz, 16U);
    REQUIRE(addr != 0U);
    CHECK((addr % 16U) == 0U);
    blocks.push_back(addr);
  }
  CHECK(allocator.AllocationCount() == k_many_blocks);
  CHECK(allocator.MetadataBytes() > initial_meta);  // Grew host TLSF slabs cleanly!
  CHECK(allocator.CheckIntegrity());

  // Free even-indexed blocks first (maximally fragmented free list across all TLSF bins), reject
  // double-free & interior frees, then free odd-indexed blocks to exercise 3-way coalescing.
  for (std::size_t i = 0U; i < k_many_blocks; i += 2U) {
    CHECK(allocator.Free(blocks[i]));
    if (i < 16U) {
      CHECK_FALSE(allocator.Free(blocks[i]));            // Double-free rejected
      CHECK_FALSE(allocator.Free(blocks[i + 1U] + 8U));  // Interior address rejected
    }
  }
  CHECK(allocator.AllocationCount() == k_many_blocks / 2U);
  CHECK(allocator.CheckIntegrity());

  for (std::size_t i = 1U; i < k_many_blocks; i += 2U) {
    CHECK(allocator.Free(blocks[i]));
  }
  CHECK(allocator.AllocationCount() == 0U);
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.CheckIntegrity());

  // Verify 100% coalesced pool accepts a single full-pool allocation and guest RAM was untouched.
  const std::uint32_t full = allocator.Allocate(k_pool_size, 65536U);
  REQUIRE(full == k_guest_base);
  CHECK(allocator.UsedBytes() == k_pool_size);
  CHECK(allocator.Allocate(16U, 16U) == 0U);
  CHECK(allocator.Free(full));
  CHECK(allocator.UsedBytes() == 0U);
  CHECK(allocator.CheckIntegrity());

  for (const std::uint8_t byte : guest_ram) {
    REQUIRE(byte == 0xA5U);
  }
}
