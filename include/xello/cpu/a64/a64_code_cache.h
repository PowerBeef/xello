// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/jit_code_writer.h"
#include "xello/memory/dirty_tracker.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::cpu::a64 {

// Maximum single MAP_JIT pool size: 128 MiB guarantees ARM64 +/-128 MiB B/BL reach without veneers.
inline constexpr std::size_t max_jit_pool_bytes = 128ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t default_jit_pool_bytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t default_guest_code_base = 0x80000000U;
inline constexpr std::uint32_t default_guest_code_size = 0x20000000U;  // 512 MiB title region

struct A64CodeCacheConfig {
  std::size_t pool_size_bytes = default_jit_pool_bytes;
  std::uint32_t guest_code_base = default_guest_code_base;
  std::uint32_t guest_code_size = default_guest_code_size;
};

// Re-entrant RAII guard for Apple Silicon MAP_JIT W^X write-enable / icache-flush / execute-enable.
// Delegates 100% of W^X transitions and icache invalidation through
// JitCodeWriter::ScopedWriteSession with zero W^X EXC_BAD_ACCESS faults.
class ScopedJitWriteLock {
 public:
  ScopedJitWriteLock() noexcept = default;
  ~ScopedJitWriteLock() noexcept = default;

  ScopedJitWriteLock(const ScopedJitWriteLock&) = delete;
  ScopedJitWriteLock& operator=(const ScopedJitWriteLock&) = delete;
  ScopedJitWriteLock(ScopedJitWriteLock&&) = delete;
  ScopedJitWriteLock& operator=(ScopedJitWriteLock&&) = delete;

  // Registers a range to invalidate via JitCodeWriter::FlushICache before switching back to
  // execute. When nested inside an outer ScopedJitWriteLock batch window (CPU-OPT-14), contiguous
  // ranges are coalesced and flushed in a single sys_icache_invalidate on outermost scope exit.
  void RegisterFlushRange(void* start, std::size_t bytes) noexcept;

  // Immediately flushes a specific code range.
  static void FlushICache(void* start, std::size_t bytes) noexcept;

  // Process-wide telemetry counters for MAP_JIT W^X write transitions & icache invalidations.
  [[nodiscard]] static std::uint64_t WxToggleCount() noexcept;
  [[nodiscard]] static std::uint64_t ICacheFlushCount() noexcept;

 private:
  JitCodeWriter::ScopedWriteSession session_;
};

// Summary produced by the binary code-cache instruction auditor.
struct CodeAuditReport {
  std::size_t total_instructions = 0U;
  std::size_t sme_instruction_count = 0U;
  std::size_t x18_access_count = 0U;
  std::size_t bti_count = 0U;
  std::size_t frintts_count = 0U;
  std::size_t cssc_count = 0U;
  std::size_t dc_zva_count = 0U;
  std::size_t lse_atomic_count = 0U;
  std::uint32_t first_bad_instruction = 0U;
  std::size_t first_bad_offset = 0U;

  [[nodiscard]] constexpr bool IsClean() const noexcept {
    return sme_instruction_count == 0U && x18_access_count == 0U;
  }
};

// Audits raw ARM64 32-bit machine words for prohibited instructions (SME SMSTART/SMSTOP and any
// read/write of Apple Darwin's reserved platform register x18) and counts key Apple Silicon ISA
// accelerators.
[[nodiscard]] CodeAuditReport AuditArm64Instructions(
    std::span<const std::uint32_t> instructions) noexcept;

// Owns the 16 KiB-aligned MAP_JIT executable code pool (<= 128 MiB) and flat guest-address
// indirection table (4-byte guest instruction slots -> 64-bit host code pointer) with 4 KiB
// code-page SMC invalidation.
class A64CodeCache {
 public:
  A64CodeCache() = default;
  ~A64CodeCache();

  A64CodeCache(const A64CodeCache&) = delete;
  A64CodeCache& operator=(const A64CodeCache&) = delete;
  A64CodeCache(A64CodeCache&&) = delete;
  A64CodeCache& operator=(A64CodeCache&&) = delete;

  [[nodiscard]] bool Initialize(const A64CodeCacheConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept { return initialized_; }

  // Copies finalized ARM64 machine code into the 16-byte aligned MAP_JIT arena under a single
  // batched ScopedJitWriteLock (W^X toggle -> memcpy -> sys_icache_invalidate -> execute mode).
  // Returns host entry pointer or nullptr if pool capacity is exhausted.
  [[nodiscard]] void* CommitCode(std::span<const std::uint32_t> code_words);

  // CPU-OPT-14: Atomically commits a batch of finalized ARM64 code blocks into the MAP_JIT arena
  // under ONE emit_mutex_ acquisition, ONE ScopedJitWriteLock W^X toggle, and ONE contiguous
  // sys_icache_invalidate. Returns a host entry pointer per input block (empty on error/OOM).
  [[nodiscard]] std::vector<void*> CommitCodeBatch(
      std::span<const std::span<const std::uint32_t>> code_blocks);

  // CPU-OPT-14: RAII batch commit window for multi-function prefetch/discovery bursts.
  // Holds a single outer ScopedJitWriteLock so all CommitCode() calls issued while active share
  // 1 W^X transition and 1 coalesced sys_icache_invalidate on scope exit.
  class ScopedBatchCommit {
   public:
    explicit ScopedBatchCommit(A64CodeCache& cache) noexcept : cache_(cache) {}
    ~ScopedBatchCommit() noexcept = default;

    ScopedBatchCommit(const ScopedBatchCommit&) = delete;
    ScopedBatchCommit& operator=(const ScopedBatchCommit&) = delete;
    ScopedBatchCommit(ScopedBatchCommit&&) = delete;
    ScopedBatchCommit& operator=(ScopedBatchCommit&&) = delete;

    [[nodiscard]] void* CommitCode(std::span<const std::uint32_t> code_words) {
      return cache_.CommitCode(code_words);
    }

   private:
    A64CodeCache& cache_;
    ScopedJitWriteLock write_lock_;
  };

  // Sets the default ResolveFunctionThunk returned by uncompiled or SMC-invalidated slots.
  void SetResolveThunk(void* thunk_ptr) noexcept;
  [[nodiscard]] void* resolve_thunk() const noexcept { return resolve_thunk_; }

  // Publishes a compiled host entry point for guest_addr in the flat indirection table (or
  // fallback map for addresses outside [guest_code_base, guest_code_base + guest_code_size)).
  // Optionally marks the owning 4 KiB guest page(s) in ShadowPageTable.
  void RegisterGuestEntry(std::uint32_t guest_addr, std::uint32_t guest_size, void* host_code,
                          memory::ShadowPageTable* shadow_table = nullptr);

  // Atomically publishes host_code ONLY if no SMC invalidation intersected [guest_addr,
  // +guest_size) since `expected_smc_generation` while holding page_map_mutex_ (BUG-04 linearizable
  // SMC publication fence). Returns false without touching the indirection table or ShadowPageTable
  // if an overlapping SMC invalidation raced.
  [[nodiscard]] bool TryRegisterGuestEntry(std::uint32_t guest_addr, std::uint32_t guest_size,
                                           void* host_code, std::uint64_t expected_smc_generation,
                                           memory::ShadowPageTable* shadow_table = nullptr);

  // Span-explicit variant of TryRegisterGuestEntry for functions whose lowest reachable block PC
  // `span_start` precedes `guest_addr`.
  [[nodiscard]] bool TryRegisterGuestEntrySpan(std::uint32_t guest_addr, std::uint32_t span_start,
                                               std::uint32_t span_size, void* host_code,
                                               std::uint64_t expected_smc_generation,
                                               memory::ShadowPageTable* shadow_table = nullptr);

  // [P0-AOT-02]: Descriptor for atomic all-or-nothing batch registration into the indirection
  // table.
  struct GuestEntryRegistration {
    std::uint32_t guest_addr = 0U;
    std::uint32_t span_start = 0U;  // Defaults to guest_addr if 0.
    std::uint32_t span_size = 4U;
    void* host_code = nullptr;
    std::span<const std::uint32_t> extra_covered_pages{};
  };

  // [P0-AOT-02]: Atomically verifies EVERY entry in `entries` (and every `extra_covered_pages`
  // 4 KiB page) against SMC invalidations since `expected_smc_generation` under a SINGLE
  // page_map_mutex_ acquisition, publishing either ALL entries together or ZERO entries so a
  // concurrent `icbi` can never leave fn[0] live with a direct BL/B into an unregistered stale fn!
  [[nodiscard]] bool TryRegisterGuestEntryBatch(std::span<const GuestEntryRegistration> entries,
                                                std::uint64_t expected_smc_generation,
                                                memory::ShadowPageTable* shadow_table = nullptr);

  // [P0-CPU-01]: Marks the end of permanent runtime thunks (HostToGuest/GuestToHost/Resolve) at
  // the start of the MAP_JIT pool so Tier-1 epoch flushes rewind write_offset_ here without
  // overwriting permanent thunks.
  void MarkStubRegionEnd() noexcept;

  // [P0-CPU-01]: Safe-point Tier-1 cache epoch flush (requires NO guest thread currently executing
  // inside Tier-1 code). Resets all indirection-table entries pointing into Tier-1 space back to
  // resolve_thunk_ while preserving active Tier-2 .xlaot / promoted entries, rewinds write_offset_
  // to stub_end_offset_, unmaps any temporary live overflow slabs, and returns flushed Tier-1 host
  // PC ranges for symbol-table cleanup.
  std::size_t FlushTier1Epoch(
      memory::ShadowPageTable* shadow_table = nullptr,
      std::vector<std::pair<std::uintptr_t, std::uintptr_t>>* out_flushed_ranges = nullptr);

  // [P0-CPU-01]: Live-safe Tier-1 epoch rotation when CommitCode exhausts capacity while guest
  // threads have active Tier-1 frames on their stacks: resets Tier-1 indirection slots back to
  // resolve_thunk_ (preserving Tier-2 entries), keeps old Tier-1 slabs mapped for active return
  // addresses until the next safe-point FlushTier1Epoch / Shutdown, and switches allocation onto
  // a fresh bounded MAP_JIT slab.
  [[nodiscard]] bool RotateLiveTier1Epoch(
      memory::ShadowPageTable* shadow_table = nullptr,
      std::vector<std::pair<std::uintptr_t, std::uintptr_t>>* out_flushed_ranges = nullptr);

  // Returns true if any InvalidateGuestRange call after `expected_smc_generation` intersected
  // [guest_addr, guest_addr + max(guest_size, 4)).
  [[nodiscard]] bool HasRangeBeenInvalidatedSince(
      std::uint32_t guest_addr, std::uint32_t guest_size,
      std::uint64_t expected_smc_generation) const noexcept;

  // Looks up the host code pointer for guest_addr. Returns nullptr if uncompiled or invalidated
  // (i.e. raw slot is null or equals resolve_thunk_).
  [[nodiscard]] void* LookupCompiledEntry(std::uint32_t guest_addr) const noexcept;

  // Returns the dispatch target for guest_addr (compiled host entry or resolve_thunk_).
  [[nodiscard]] void* GetIndirectionEntry(std::uint32_t guest_addr) const noexcept;

  // SMC invalidation: resets all compiled indirection slots intersecting [guest_addr, +size)
  // (expanded to 4 KiB code-page granularity) back to resolve_thunk_ and clears
  // has_translated_code in ShadowPageTable. Returns the number of slots invalidated.
  std::size_t InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size,
                                   memory::ShadowPageTable* shadow_table = nullptr);

  // Resets all registered guest indirection slots whose target host PC lies in
  // [host_begin, host_end) back to resolve_thunk_ (used before munmap of an AOT MAP_JIT arena).
  std::size_t ResetHostRangeToResolve(std::uintptr_t host_begin, std::uintptr_t host_end) noexcept;

  // Monotonic SMC invalidation counter bumped on every InvalidateGuestRange call.
  [[nodiscard]] std::uint64_t smc_generation() const noexcept {
    return smc_generation_.load(std::memory_order_acquire);
  }

  // Raw base pointers & metadata (pinned into ARM64 register x23).
  [[nodiscard]] void* const* indirection_table_raw() const noexcept {
    return reinterpret_cast<void* const*>(indirection_table_);
  }
  [[nodiscard]] std::uint32_t guest_code_base() const noexcept { return guest_code_base_; }
  [[nodiscard]] std::uint32_t guest_code_size() const noexcept { return guest_code_size_; }

  [[nodiscard]] std::uintptr_t pool_start() const noexcept {
    return reinterpret_cast<std::uintptr_t>(pool_base_);
  }
  [[nodiscard]] std::uintptr_t pool_end() const noexcept {
    return reinterpret_cast<std::uintptr_t>(pool_base_) + pool_size_;
  }
  [[nodiscard]] std::size_t pool_capacity_bytes() const noexcept { return pool_size_; }
  [[nodiscard]] std::size_t stub_end_offset() const noexcept { return stub_end_offset_; }
  [[nodiscard]] std::size_t high_watermark_bytes() const noexcept {
    return std::max(stub_end_offset_, (pool_size_ * 9U) / 10U);
  }
  [[nodiscard]] bool IsHighWatermark(std::size_t pending_bytes = 0U) const noexcept {
    if (!initialized_ || pool_size_ == 0U) {
      return false;
    }
    const std::size_t used = write_offset_.load(std::memory_order_acquire);
    if (pending_bytes > pool_size_ || used > pool_size_ - pending_bytes) {
      return true;
    }
    return (used + pending_bytes) >= high_watermark_bytes();
  }
  [[nodiscard]] std::size_t used_bytes() const noexcept {
    return write_offset_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t committed_block_count() const noexcept {
    return committed_blocks_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t cache_epoch() const noexcept {
    return cache_epoch_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t flush_count() const noexcept {
    return flush_count_.load(std::memory_order_acquire);
  }

  // Lock-free and async-signal-safe check covering both the primary MAP_JIT pool and any live
  // overflow Tier-1 epoch slabs.
  [[nodiscard]] bool ContainsHostPc(std::uintptr_t host_pc) const noexcept;

  // Audits all committed instruction words currently residing in the MAP_JIT pool.
  [[nodiscard]] CodeAuditReport AuditAllCommittedCode() const;

 private:
  struct CommittedSpan {
    const std::uint8_t* slab_base = nullptr;
    std::size_t byte_offset = 0U;
    std::size_t word_count = 0U;
  };

  struct AtomicSlabRange {
    std::atomic<std::uintptr_t> begin{0U};
    std::atomic<std::uintptr_t> end{0U};
  };

  struct OwnedOverflowSlab {
    std::uint8_t* base = nullptr;
    std::size_t size = 0U;
  };

  static constexpr std::size_t k_max_overflow_slabs = 8U;

  [[nodiscard]] bool IsInIndirectionRange(std::uint32_t guest_addr) const noexcept {
    return guest_addr >= guest_code_base_ && (guest_addr - guest_code_base_) < guest_code_size_ &&
           ((guest_addr & 3U) == 0U);
  }

  [[nodiscard]] std::size_t IndirectionSlotIndex(std::uint32_t guest_addr) const noexcept {
    return static_cast<std::size_t>((guest_addr - guest_code_base_) >> 2U);
  }

  void RegisterGuestEntryLocked(std::uint32_t guest_addr, std::uint32_t effective_size,
                                std::uint32_t first_page, std::uint32_t last_page, void* host_code,
                                memory::ShadowPageTable* shadow_table);

  // Resets all registered guest entries pointing into any of `tier1_ranges` back to resolve_thunk_
  // while leaving Tier-2 .xlaot / promoted entries outside those ranges untouched.
  // Caller must hold both emit_mutex_ and page_map_mutex_ (strict order: emit -> page_map).
  std::size_t ResetHostRangesLocked(
      std::span<const std::pair<std::uintptr_t, std::uintptr_t>> tier1_ranges,
      memory::ShadowPageTable* shadow_table) noexcept;

  bool initialized_ = false;
  std::uint8_t* pool_base_ = nullptr;
  std::uint8_t* active_pool_base_ = nullptr;
  std::size_t pool_size_ = 0U;
  std::size_t stub_end_offset_ = 0U;
  std::size_t stub_span_count_ = 0U;
  std::atomic<std::size_t> write_offset_{0U};
  std::atomic<std::size_t> committed_blocks_{0U};
  std::atomic<std::uint64_t> cache_epoch_{0U};
  std::atomic<std::uint64_t> flush_count_{0U};

  std::uint32_t guest_code_base_ = default_guest_code_base;
  std::uint32_t guest_code_size_ = default_guest_code_size;
  std::atomic<void*>* indirection_table_ = nullptr;
  std::size_t indirection_table_bytes_ = 0U;
  void* resolve_thunk_ = nullptr;

  mutable std::mutex emit_mutex_;
  std::vector<CommittedSpan> committed_spans_;
  std::vector<OwnedOverflowSlab> overflow_slabs_;
  std::array<AtomicSlabRange, k_max_overflow_slabs> overflow_slab_ranges_{};

  // Tracks which 4 KiB guest code pages currently hold compiled entries (so SMC invalidation
  // touches only populated pages and never faults untouched demand-paged indirection memory).
  struct GuestPageRange {
    std::uint32_t first_page = 0U;
    std::uint32_t last_page = 0U;
  };
  struct SmcInvalidationRecord {
    std::uint64_t generation = 0U;
    std::uint32_t guest_start = 0U;
    std::uint64_t guest_end = 0U;
  };
  static constexpr std::size_t smc_history_capacity = 4096U;

  [[nodiscard]] bool HasRangeBeenInvalidatedSinceLocked(
      std::uint32_t range_start, std::uint64_t range_end,
      std::uint64_t expected_smc_generation) const noexcept;

  mutable std::shared_mutex page_map_mutex_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> page_to_guest_entries_;
  std::unordered_map<std::uint32_t, GuestPageRange> entry_page_ranges_;
  std::unordered_map<std::uint32_t, void*> fallback_entries_;
  std::vector<SmcInvalidationRecord> smc_history_;
  std::atomic<std::uint64_t> smc_generation_{0U};
};

}  // namespace xello::cpu::a64
