// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/dirty_tracker.h"

#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

TEST_CASE("DirtyTracker polarity, Memory store-before-dirty integration, and wrap-around",
          "[memory][dirty]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  auto& tracker = mem.dirty_tracker();
  CHECK(xello::memory::DirtyTracker::MetadataBytes() == 131072U);
  CHECK((reinterpret_cast<std::uintptr_t>(tracker.RawTableData()) %
         xello::memory::cache_line_bytes) == 0U);

  // All pages start clean (1).
  CHECK(!tracker.IsPageDirty(0U));
  CHECK(!tracker.IsPageDirty(1U));
  CHECK(!tracker.IsPageDirty(xello::memory::physical_page_count_4k - 1U));
  CHECK(tracker.RawTableData()[0] == xello::memory::DirtyTracker::clean_state);

  // VirtualHeap writes (< 0xA0000000) must NOT mark physical dirty pages.
  const std::uint32_t va =
      mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kReadWrite);
  REQUIRE(va != 0U);
  mem.Write<std::uint32_t>(va, 0x11223344U);
  CHECK(!tracker.HasDirtyPagesInRange(
      0U, static_cast<std::uint32_t>(xello::memory::physical_ram_size)));

  // Physical mirror writes mark exact 4 KiB pages dirty (0) AFTER the store.
  mem.Write<std::uint32_t>(0xA0005000U, 0x12345678U);  // Physical page 5
  mem.Write<std::uint32_t>(0xC000A000U, 0x87654321U);  // Physical page 10
  mem.Write<std::uint32_t>(0xE0000000U, 0xAABBCCDDU);  // Physical page 1 (+0x1000)
  mem.Write<std::uint32_t>(0xFFFFF000U, 0xDEADBEEFU);  // Physical page 0 (wrap-around)

  CHECK(tracker.RawTableData()[0] == xello::memory::DirtyTracker::dirty_state);
  CHECK(tracker.RawTableData()[1] == xello::memory::DirtyTracker::dirty_state);
  CHECK(tracker.RawTableData()[5] == xello::memory::DirtyTracker::dirty_state);
  CHECK(tracker.RawTableData()[10] == xello::memory::DirtyTracker::dirty_state);
  CHECK(tracker.RawTableData()[2] == xello::memory::DirtyTracker::clean_state);

  std::vector<std::uint32_t> consumed_pages;
  const std::uint32_t count = tracker.ConsumeDirtyPagesInRange(
      0U, 16U * xello::memory::guest_page_size_4k,
      [&consumed_pages](std::uint32_t page_index) { consumed_pages.push_back(page_index); });
  CHECK(count == 4U);
  CHECK(consumed_pages == std::vector<std::uint32_t>{0U, 1U, 5U, 10U});

  // Consumed pages are now clean for default consumer (kTextureCache); re-consuming finds 0 pages,
  // while other consumers (e.g. kVertexBufferCache) still see the page dirty until they consume!
  CHECK((tracker.RawTableData()[0] &
         xello::memory::DirtyConsumerBit(xello::memory::DirtyConsumer::kTextureCache)) != 0U);
  CHECK(!tracker.IsPageDirty(0U, xello::memory::DirtyConsumer::kTextureCache));
  CHECK(tracker.IsPageDirty(0U, xello::memory::DirtyConsumer::kVertexBufferCache));
  CHECK(tracker.ConsumeDirtyPagesInRange(0U, 16U * xello::memory::guest_page_size_4k,
                                         [](std::uint32_t) {}) == 0U);
}

TEST_CASE("DirtyTracker 6-thread concurrent STRB/SWPALB stress test has zero lost updates",
          "[memory][dirty]") {
  constexpr std::uint32_t kThreadCount = 6U;
  constexpr std::uint32_t kPageCount = 64U;
  constexpr std::uint32_t kIterationsPerThread = 20000U;

  auto tracker = std::make_unique<xello::memory::DirtyTracker>();
  // 64 x 4 KiB pages, each holding 6 atomic uint64_t sequence slots (one per Xenon thread).
  std::vector<std::uint8_t> ram(kPageCount * xello::memory::guest_page_size_4k, 0U);
  auto* page_slots = reinterpret_cast<std::atomic<std::uint64_t>*>(ram.data());
  constexpr std::size_t kU64PerPage = xello::memory::guest_page_size_4k / sizeof(std::uint64_t);

  std::array<std::uint64_t, kPageCount * kThreadCount> observed_seq{};
  std::array<std::uint64_t, kPageCount * kThreadCount> expected_final_seq{};
  std::atomic<bool> start_flag{false};
  std::atomic<bool> writers_done{false};
  std::atomic<std::uint64_t> total_consumed{0U};

  // Consumer thread simulates GPU texture cache validator atomically clearing dirty bytes via
  // SWPALB (exchange(1, acq_rel)) BEFORE reading and hashing each page.
  std::thread consumer([&]() {
    auto process_page = [&](std::uint32_t page) {
      const std::size_t page_u64_base = static_cast<std::size_t>(page) * kU64PerPage;
      for (std::uint32_t tid = 0U; tid < kThreadCount; ++tid) {
        const std::uint64_t val =
            page_slots[page_u64_base + (tid * 16U)].load(std::memory_order_relaxed);
        auto& slot = observed_seq[(static_cast<std::size_t>(page) * kThreadCount) + tid];
        if (val > slot) {
          slot = val;
        }
      }
      // Exercise FEAT_CRC32 page hashing concurrently as well.
      volatile std::uint32_t digest =
          xello::memory::DirtyTracker::HashPage4K(ram.data() + (page * 4096U));
      (void)digest;
      total_consumed.fetch_add(1U, std::memory_order_relaxed);
    };

    while (!writers_done.load(std::memory_order_acquire)) {
      tracker->ConsumeDirtyPagesInRange(0U, kPageCount * xello::memory::guest_page_size_4k,
                                        process_page);
    }
    // Final drain after all writers joined guarantees every last write is observed.
    tracker->ConsumeDirtyPagesInRange(0U, kPageCount * xello::memory::guest_page_size_4k,
                                      process_page);
  });

  std::vector<std::thread> writers;
  writers.reserve(kThreadCount);
  for (std::uint32_t tid = 0U; tid < kThreadCount; ++tid) {
    writers.emplace_back([&, tid]() {
      while (!start_flag.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      std::uint64_t seq = 0U;
      for (std::uint32_t iter = 0U; iter < kIterationsPerThread; ++iter) {
        const std::uint32_t page = (iter * 7U + tid * 11U) & (kPageCount - 1U);
        ++seq;
        const std::size_t page_u64_base = static_cast<std::size_t>(page) * kU64PerPage;
        // Strict store-before-dirty ordering: write payload FIRST, then mark page dirty (0).
        page_slots[page_u64_base + (tid * 16U)].store(seq, std::memory_order_relaxed);
        tracker->MarkPageDirty(page);
        expected_final_seq[(static_cast<std::size_t>(page) * kThreadCount) + tid] = seq;
      }
    });
  }

  start_flag.store(true, std::memory_order_release);
  for (auto& writer : writers) {
    writer.join();
  }
  writers_done.store(true, std::memory_order_release);
  consumer.join();

  CHECK(total_consumed.load() > 0U);
  for (std::uint32_t page = 0U; page < kPageCount; ++page) {
    for (std::uint32_t tid = 0U; tid < kThreadCount; ++tid) {
      const std::size_t idx = (static_cast<std::size_t>(page) * kThreadCount) + tid;
      CHECK(observed_seq[idx] == expected_final_seq[idx]);
    }
  }
}

TEST_CASE("FEAT_CRC32 HashPage4K matches RFC 3720 CRC32C and exceeds 8 GB/s throughput KPI",
          "[memory][dirty][crc32]") {
  // Standard RFC 3720 / iSCSI CRC32C test vector: "123456789" -> 0xE3069283.
  constexpr std::array<char, 9> kRfcVector{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
  CHECK(xello::memory::DirtyTracker::HashBytes(kRfcVector.data(), kRfcVector.size()) ==
        0xE3069283U);

  // Verify HashPage4K matches HashBytes bit-for-bit and detects single-bit flips.
  alignas(128) std::array<std::uint8_t, 4096> page{};
  for (std::size_t i = 0U; i < page.size(); ++i) {
    page[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xFFU);
  }
  const std::uint32_t h_page = xello::memory::DirtyTracker::HashPage4K(page.data());
  const std::uint32_t h_bytes = xello::memory::DirtyTracker::HashBytes(page.data(), page.size());
  CHECK(h_page == h_bytes);

  page[2047] ^= 0x01U;
  CHECK(xello::memory::DirtyTracker::HashPage4K(page.data()) != h_page);
  page[2047] ^= 0x01U;
  CHECK(xello::memory::DirtyTracker::HashPage4K(page.data()) == h_page);

  // Throughput benchmark: hash 256 MiB across a 256 KiB cache-warm buffer (64 x 4 KiB pages).
  constexpr std::size_t kBufferPages = 64U;
  constexpr std::size_t kRounds = 1024U;  // 64 * 1024 * 4096 = 256 MiB
  constexpr std::size_t kTotalBytes = kBufferPages * 4096ULL * kRounds;

  std::vector<std::uint8_t> buffer(kBufferPages * 4096U);
  for (std::size_t i = 0U; i < buffer.size(); ++i) {
    buffer[i] = static_cast<std::uint8_t>((i * 29U + 7U) & 0xFFU);
  }

  // Warmup pass.
  std::uint32_t sink = 0U;
  for (std::size_t p = 0U; p < kBufferPages; ++p) {
    sink ^= xello::memory::DirtyTracker::HashPage4K(buffer.data() + (p * 4096U));
  }

  const auto start = std::chrono::steady_clock::now();
  for (std::size_t r = 0U; r < kRounds; ++r) {
    for (std::size_t p = 0U; p < kBufferPages; ++p) {
      sink ^= xello::memory::DirtyTracker::HashPage4K(buffer.data() + (p * 4096U), sink);
    }
  }
  const auto end = std::chrono::steady_clock::now();
  const double elapsed_sec = std::chrono::duration<double>(end - start).count();
  const double gb_per_sec =
      (static_cast<double>(kTotalBytes) / (1024.0 * 1024.0 * 1024.0)) / elapsed_sec;
  const double us_per_page = (elapsed_sec * 1e6) / static_cast<double>(kBufferPages * kRounds);

  CAPTURE(sink, elapsed_sec, gb_per_sec, us_per_page);
  CHECK(elapsed_sec > 0.0);
  CHECK(gb_per_sec > 0.0);
#if defined(__OPTIMIZE__) && !defined(XELLO_DEBUG)
  // Quantitative Phase 1 KPI (macos-arm64-profile / release): > 8 GB/s per core (< 0.5 us/page).
  CHECK(gb_per_sec > 8.0);
  CHECK(us_per_page < 0.5);
#endif
}

TEST_CASE("ShadowPageTable and DirtyTracker cover OOB, SMC clear, MarkAllDirty, and CRC32 tails",
          "[memory][dirty]") {
  // 1. ShadowPageTable: StoreAddress, OOB bounds, MarkTranslatedCode/ClearTranslatedCode, moved.
  xello::memory::ShadowPageTable table;
  CHECK(table.Load(xello::memory::virtual_page_count_4k).raw == 0U);
  xello::memory::ShadowPageEntry custom{};
  custom.SetAllocated(true);
  custom.SetAccess(xello::memory::PageAccess::kExecuteRead);
  table.Store(xello::memory::virtual_page_count_4k, custom);  // OOB safe no-op
  table.SetRange(xello::memory::virtual_page_count_4k, 4U, custom);
  table.SetRange(0U, 0U, custom);

  table.StoreAddress(0x82010000U, custom);
  CHECK(table.LoadAddress(0x82010000U) == custom);
  CHECK(table.ComputeHostPage16KUnion(0x82010000U) == xello::memory::PageAccess::kReadOnly);
  CHECK(table.HasMixedSubPageState(0x82010000U));

  // MarkTranslatedCode & ClearTranslatedCode (including size == 0 guards and multi-page span).
  table.MarkTranslatedCode(0x82010000U, 0U, 0x111111U);
  CHECK(!table.LoadAddress(0x82010000U).HasTranslatedCode());
  table.MarkTranslatedCode(0x82010000U, 0x5000U, 0x345678U);
  CHECK(table.LoadAddress(0x82010000U).HasTranslatedCode());
  CHECK(table.LoadAddress(0x82014000U).HasTranslatedCode());
  CHECK(table.LoadAddress(0x82010000U).CodeHash24() == 0x345678U);

  table.ClearTranslatedCode(0x82010000U, 0U);
  CHECK(table.LoadAddress(0x82010000U).HasTranslatedCode());
  table.ClearTranslatedCode(0x82010000U, 0x5000U);
  CHECK(!table.LoadAddress(0x82010000U).HasTranslatedCode());
  CHECK(!table.LoadAddress(0x82014000U).HasTranslatedCode());
  CHECK(table.LoadAddress(0x82010000U).CodeHash24() == 0U);

  // Moved-from ShadowPageTable safely returns defaults on all methods.
  xello::memory::ShadowPageTable moved_to(std::move(table));
  CHECK(moved_to.LoadAddress(0x82010000U).IsAllocated());
  table.Clear();
  CHECK(table.Load(0U).raw == 0U);
  table.Store(0U, custom);
  table.SetRange(0U, 1U, custom);
  CHECK(table.ComputeHostPage16KUnion(0U) == xello::memory::PageAccess::kNoAccess);
  CHECK(!table.HasMixedSubPageState(0U));
  table.UpdateHostPage16KMixedFlags(0U);
  table.MarkTranslatedCode(0U, 0x1000U, 0x123U);
  table.ClearTranslatedCode(0U, 0x1000U);

  // 2. DirtyTracker: MarkAllDirty, relaxed/OOB paths, HasDirtyPagesInRange, zero-length guards.
  auto tracker = std::make_unique<xello::memory::DirtyTracker>();
  tracker->MarkAllDirty();
  CHECK(tracker->IsPageDirty(0U));
  CHECK(tracker->IsPageDirty(65536U));
  CHECK(tracker->IsPageDirty(xello::memory::physical_page_count_4k - 1U));
  CHECK(tracker->HasDirtyPagesInRange(0x10000U, 0x4000U));
  tracker->ResetAllClean();
  CHECK(!tracker->HasDirtyPagesInRange(0x10000U, 0x4000U));

  tracker->MarkPageDirty(xello::memory::physical_page_count_4k);
  tracker->MarkPageDirtyRelaxed(xello::memory::physical_page_count_4k);
  tracker->MarkPageDirtyRelaxed(42U);
  CHECK(tracker->IsPageDirty(42U));
  CHECK(tracker->ConsumeDirtyPage(42U));
  CHECK(!tracker->ConsumeDirtyPage(42U));
  CHECK(!tracker->ConsumeDirtyPage(xello::memory::physical_page_count_4k));

  tracker->MarkPhysicalAddressDirty(0x00050000U);
  CHECK(tracker->HasDirtyPagesInRange(0x00050000U, 0x1000U));
  CHECK(tracker->ConsumeDirtyPage(0x50U));

  // Zero-length guards.
  tracker->MarkRangeDirty(0x1000U, 0U);
  CHECK(!tracker->HasDirtyPagesInRange(0x1000U, 0U));
  CHECK(tracker->ConsumeDirtyPagesInRange(0x1000U, 0U, [](std::uint32_t) {}) == 0U);

  // 3. FEAT_CRC32 HashBytes tail sizes 0..79 bytes verified against software CRC32C Castagnoli.
  auto software_crc32c = [](const std::uint8_t* data, std::size_t len,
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

  CHECK(xello::memory::DirtyTracker::HashBytes(nullptr, 16U, 0x12345678U) == 0x12345678U);
  CHECK(xello::memory::DirtyTracker::HashPage4K(nullptr, 0xABCDEF01U) == 0xABCDEF01U);

  std::array<std::uint8_t, 80> sample{};
  for (std::size_t i = 0U; i < sample.size(); ++i) {
    sample[i] = static_cast<std::uint8_t>((i * 53U + 19U) & 0xFFU);
  }
  for (std::size_t len = 0U; len < sample.size(); ++len) {
    const std::uint32_t hw = xello::memory::DirtyTracker::HashBytes(sample.data(), len, 0U);
    const std::uint32_t sw = software_crc32c(sample.data(), len, 0U);
    REQUIRE(hw == sw);
  }
}

TEST_CASE("BUG-06: DirtyTracker multi-consumer active-low bitmask never blinds sibling consumers",
          "[memory][dirty][bug06]") {
  using xello::memory::DirtyConsumer;
  using xello::memory::DirtyConsumerBit;
  using xello::memory::DirtyTracker;

  auto tracker = std::make_unique<DirtyTracker>();
  constexpr std::uint32_t k_page = 7U;
  constexpr std::uint32_t k_phys_addr = k_page * xello::memory::guest_page_size_4k;

  // Starts clean for ALL consumers (0xFF).
  CHECK(tracker->RawTableData()[k_page] == DirtyTracker::clean_state);
  CHECK(!tracker->IsPageDirty(k_page, DirtyConsumer::kTextureCache));
  CHECK(!tracker->IsPageDirty(k_page, DirtyConsumer::kVertexBufferCache));
  CHECK(!tracker->IsPageDirty(k_page, DirtyConsumer::kIndexBufferCache));

  // Single 0x00 store (matching inline JIT STLRB WZR) marks ALL 8 consumers dirty simultaneously!
  tracker->MarkPageDirty(k_page);
  CHECK(tracker->RawTableData()[k_page] == DirtyTracker::dirty_state);
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kTextureCache));
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kVertexBufferCache));
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kIndexBufferCache));
  CHECK(tracker->HasDirtyPagesInRange(k_phys_addr, xello::memory::guest_page_size_4k,
                                      DirtyConsumer::kVertexBufferCache));

  // Consumer 1 (TextureCache) consumes the page: must NOT clear Consumer 2 (VertexBufferCache)!
  CHECK(tracker->ConsumeDirtyPage(k_page, DirtyConsumer::kTextureCache));
  CHECK(!tracker->ConsumeDirtyPage(k_page, DirtyConsumer::kTextureCache));
  CHECK(!tracker->IsPageDirty(k_page, DirtyConsumer::kTextureCache));
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kVertexBufferCache));
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kIndexBufferCache));

  // Consumer 2 (VertexBufferCache) independently observes and consumes the exact same write!
  std::vector<std::uint32_t> vb_pages;
  const std::uint32_t vb_count = tracker->ConsumeDirtyPagesInRange(
      k_phys_addr, xello::memory::guest_page_size_4k,
      [&vb_pages](std::uint32_t p) { vb_pages.push_back(p); }, DirtyConsumer::kVertexBufferCache);
  CHECK(vb_count == 1U);
  CHECK(vb_pages == std::vector<std::uint32_t>{k_page});
  CHECK(!tracker->IsPageDirty(k_page, DirtyConsumer::kVertexBufferCache));
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kIndexBufferCache));

  // Verify exact active-low bitmask byte: bits 0 and 1 set, bits 2..7 still 0.
  const auto expected_mask =
      static_cast<std::uint8_t>(DirtyConsumerBit(DirtyConsumer::kTextureCache) |
                                DirtyConsumerBit(DirtyConsumer::kVertexBufferCache));
  CHECK(tracker->RawTableData()[k_page] == expected_mask);

  // Subsequent CPU write (STLRB WZR -> 0x00) re-dirties ALL consumers atomically!
  tracker->MarkPageDirty(k_page);
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kTextureCache));
  CHECK(tracker->IsPageDirty(k_page, DirtyConsumer::kVertexBufferCache));

  // Concurrent two-consumer stress test: 4 CPU writer threads + 2 independent consumers polling
  // the same 32 pages concurrently with zero lost final writes for EITHER consumer!
  constexpr std::uint32_t k_writers = 4U;
  constexpr std::uint32_t k_pages = 32U;
  constexpr std::uint32_t k_iters = 10000U;
  tracker->ResetAllClean();
  std::vector<std::atomic<std::uint64_t>> page_versions(k_pages);
  for (auto& v : page_versions) {
    v.store(0ULL, std::memory_order_relaxed);
  }
  std::array<std::uint64_t, k_pages> seen_tex{};
  std::array<std::uint64_t, k_pages> seen_vb{};
  std::atomic<bool> done{false};

  auto run_consumer = [&](DirtyConsumer consumer, std::array<std::uint64_t, k_pages>& seen) {
    auto drain = [&]() {
      tracker->ConsumeDirtyPagesInRange(
          0U, k_pages * xello::memory::guest_page_size_4k,
          [&](std::uint32_t p) {
            const std::uint64_t v = page_versions[p].load(std::memory_order_acquire);
            if (v > seen[p]) {
              seen[p] = v;
            }
          },
          consumer);
    };
    while (!done.load(std::memory_order_acquire)) {
      drain();
    }
    drain();
  };

  std::thread t_tex(run_consumer, DirtyConsumer::kTextureCache, std::ref(seen_tex));
  std::thread t_vb(run_consumer, DirtyConsumer::kVertexBufferCache, std::ref(seen_vb));

  std::vector<std::thread> writers;
  writers.reserve(k_writers);
  for (std::uint32_t w = 0U; w < k_writers; ++w) {
    writers.emplace_back([&, w]() {
      for (std::uint32_t i = 0U; i < k_iters; ++i) {
        const std::uint32_t p = (w * 7U + i) % k_pages;
        page_versions[p].fetch_add(1ULL, std::memory_order_release);
        tracker->MarkPageDirty(p);
      }
    });
  }
  for (auto& t : writers) {
    t.join();
  }
  done.store(true, std::memory_order_release);
  t_tex.join();
  t_vb.join();

  for (std::uint32_t p = 0U; p < k_pages; ++p) {
    const std::uint64_t final_v = page_versions[p].load(std::memory_order_acquire);
    REQUIRE(seen_tex[p] == final_v);
    REQUIRE(seen_vb[p] == final_v);
  }
}

TEST_CASE(
    "[P1-MEM-06] ShadowPageTable 16 KiB host protection intersects to kNoAccess on PAGE_GUARD",
    "[memory][shadow_page_table][sprint13]") {
  xello::memory::ShadowPageTable spt;
  constexpr std::uint32_t k_base = 0x40000000U;
  constexpr std::uint32_t k_first_page = k_base >> xello::memory::guest_page_shift_4k;

  xello::memory::ShadowPageEntry rw_entry{};
  rw_entry.SetAccess(xello::memory::PageAccess::kReadWrite);
  rw_entry.SetAllocated(true);
  spt.SetRange(k_first_page, 4U, rw_entry);
  CHECK(spt.ComputeHostPage16KUnion(k_base) == xello::memory::PageAccess::kReadWrite);
  CHECK_FALSE(spt.HasGuardedSubPageInHostPage16K(k_base));

  // Guard a single 4 KiB sub-page (sub-page 2) inside the 16 KiB host page:
  // host protection MUST intersect to kNoAccess so hardware traps all accesses to the 16 KiB page!
  xello::memory::ShadowPageEntry guard_entry = rw_entry;
  guard_entry.SetGuard(true);
  spt.SetRange(k_first_page + 2U, 1U, guard_entry);
  CHECK(spt.HasGuardedSubPageInHostPage16K(k_base));
  CHECK(spt.HasGuardedSubPageInHostPage16K(k_base + 0x3FFFU));
  CHECK(spt.ComputeHostPage16KUnion(k_base) == xello::memory::PageAccess::kNoAccess);
  CHECK(spt.ComputeHostPage16KUnion(k_base + 0x1000U) == xello::memory::PageAccess::kNoAccess);
  CHECK(spt.HasMixedSubPageState(k_base));

  // Clearing the guard flag restores the union (kReadWrite) across all 4 sub-pages.
  spt.SetRange(k_first_page + 2U, 1U, rw_entry);
  CHECK_FALSE(spt.HasGuardedSubPageInHostPage16K(k_base));
  CHECK(spt.ComputeHostPage16KUnion(k_base) == xello::memory::PageAccess::kReadWrite);
}
