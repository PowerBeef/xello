// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace xmetal::cpu::aot {

inline constexpr std::uint64_t default_aot_hot_threshold = 64ULL;
inline constexpr std::size_t default_profiler_function_slots = 65536U;
inline constexpr std::size_t default_profiler_indirect_slots = 8192U;
inline constexpr std::size_t max_inline_indirect_targets = 16U;

// Guest function bounds imported from XEX2 .pdata or static CFG discovery.
struct PdataFunctionRange {
  std::uint32_t start_addr = 0U;
  std::uint32_t end_addr = 0U;
};

// Runtime-observed indirect branch (bctr / blr) or switch-table target set for a single site.
struct ObservedIndirectSite {
  std::uint32_t site_addr = 0U;
  std::vector<std::uint32_t> targets;
};

// Prioritized hot function selected for background Tier-2 AOT compilation.
struct HotFunctionCandidate {
  std::uint32_t guest_addr = 0U;
  std::uint32_t guest_end_addr = 0U;  // 0 when exact .pdata end is unknown (CFG auto-scan).
  std::uint64_t execution_count = 0U;
  std::vector<ObservedIndirectSite> indirect_sites;
};

struct CfgProfilerStats {
  std::uint64_t total_entries_recorded = 0U;
  std::uint64_t total_indirect_records = 0U;
  std::size_t tracked_functions = 0U;
  std::size_t hot_functions = 0U;
  std::size_t compiled_functions = 0U;
  std::size_t tracked_indirect_sites = 0U;
  std::size_t registered_pdata_ranges = 0U;
};

// Lock-free runtime CFG profiler recording hot-function invocation counts and runtime-observed
// indirect branch (bctr/blr) targets merged with XEX2 .pdata bounds.
class CfgProfiler {
 public:
  explicit CfgProfiler(std::uint64_t hot_threshold = default_aot_hot_threshold,
                       std::size_t function_table_slots = default_profiler_function_slots,
                       std::size_t indirect_table_slots = default_profiler_indirect_slots);
  ~CfgProfiler() = default;

  CfgProfiler(const CfgProfiler&) = delete;
  CfgProfiler& operator=(const CfgProfiler&) = delete;
  CfgProfiler(CfgProfiler&&) = delete;
  CfgProfiler& operator=(CfgProfiler&&) = delete;

  // Lock-free hot-path counter increment. Returns updated execution count for `guest_addr`.
  std::uint64_t RecordFunctionEntry(std::uint32_t guest_addr) noexcept;

  // Lock-free fast path for recording a runtime-observed indirect bctr/blr jump target.
  void RecordIndirectTarget(std::uint32_t site_addr, std::uint32_t target_addr);

  // Records a complete switch-table target list discovered statically or dynamically at bctr.
  void RecordSwitchTable(std::uint32_t bctr_addr, std::span<const std::uint32_t> targets);

  // Registers XEX2 .pdata function bounds [start_addr, end_addr) for exact CFG discovery.
  void RegisterFunctionBounds(std::uint32_t start_addr, std::uint32_t end_addr);
  void RegisterPdataFunctions(std::span<const PdataFunctionRange> ranges);

  // Marks a function as compiled (excluded from subsequent CollectHotCandidates calls) or
  // clears the mark on SMC invalidation so rewritten hot code can re-tier.
  void MarkCompiled(std::uint32_t guest_addr) noexcept;
  void ClearCompiledMark(std::uint32_t guest_addr) noexcept;
  [[nodiscard]] bool IsCompiled(std::uint32_t guest_addr) const noexcept;

  // Configures or queries the hotness threshold (default 64, wired to CVar cpu.aot_hot_threshold).
  void SetHotThreshold(std::uint64_t threshold) noexcept {
    hot_threshold_.store(threshold > 0ULL ? threshold : 1ULL, std::memory_order_release);
  }
  [[nodiscard]] std::uint64_t HotThreshold() const noexcept {
    return hot_threshold_.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::uint64_t GetExecutionCount(std::uint32_t guest_addr) const noexcept;
  [[nodiscard]] std::uint32_t LookupFunctionEnd(std::uint32_t start_addr) const;
  [[nodiscard]] std::vector<std::uint32_t> GetObservedIndirectTargets(
      std::uint32_t site_addr) const;
  [[nodiscard]] std::vector<ObservedIndirectSite> GetIndirectTargetsInRange(
      std::uint32_t start_addr, std::uint32_t end_addr) const;

  // Collects up to `max_count` highest-frequency uncompiled functions meeting HotThreshold(),
  // attaching merged .pdata bounds and runtime-observed indirect/switch targets.
  [[nodiscard]] std::vector<HotFunctionCandidate> CollectHotCandidates(
      std::size_t max_count = 64U) const;

  [[nodiscard]] CfgProfilerStats Stats() const;
  void Reset();

 private:
  struct alignas(32) FunctionSlot {
    std::atomic<std::uint32_t> guest_addr{0U};
    std::atomic<std::uint32_t> compiled_flag{0U};
    std::atomic<std::uint64_t> exec_count{0U};
  };

  struct IndirectSiteSlot {
    std::atomic<std::uint32_t> site_addr{0U};
    std::atomic<std::uint32_t> target_count{0U};
    std::array<std::atomic<std::uint32_t>, max_inline_indirect_targets> targets{};
  };

  [[nodiscard]] std::size_t FindOrClaimFunctionSlot(std::uint32_t guest_addr) noexcept;
  [[nodiscard]] std::size_t FindFunctionSlot(std::uint32_t guest_addr) const noexcept;
  [[nodiscard]] std::size_t FindOrClaimIndirectSlot(std::uint32_t site_addr) noexcept;
  [[nodiscard]] std::size_t FindIndirectSlot(std::uint32_t site_addr) const noexcept;

  std::atomic<std::uint64_t> hot_threshold_{default_aot_hot_threshold};
  std::atomic<std::uint64_t> total_entries_{0U};
  std::atomic<std::uint64_t> total_indirect_{0U};

  std::size_t func_slot_mask_ = 0U;
  std::vector<FunctionSlot> func_slots_;

  std::size_t indirect_slot_mask_ = 0U;
  std::vector<IndirectSiteSlot> indirect_slots_;

  mutable std::mutex metadata_mutex_;
  std::unordered_map<std::uint32_t, std::uint32_t> pdata_bounds_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> overflow_indirect_targets_;
};

}  // namespace xmetal::cpu::aot
