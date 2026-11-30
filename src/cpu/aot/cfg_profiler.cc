// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/aot/cfg_profiler.h"

#include <algorithm>
#include <bit>
#include <ranges>

namespace xmetal::cpu::aot {

namespace {

[[nodiscard]] std::size_t RoundUpPowerOfTwo(std::size_t value, std::size_t min_value) noexcept {
  const std::size_t clamped = std::max(value, min_value);
  return std::bit_ceil(clamped);
}

[[nodiscard]] std::size_t HashGuestAddr(std::uint32_t addr, std::size_t mask) noexcept {
  // Fibonacci / Knuth multiplicative hash for 4-byte aligned guest addresses.
  const std::uint32_t mixed = (addr >> 2U) * 0x9E3779B1U;
  return static_cast<std::size_t>(mixed ^ (mixed >> 16U)) & mask;
}

}  // namespace

CfgProfiler::CfgProfiler(std::uint64_t hot_threshold, std::size_t function_table_slots,
                         std::size_t indirect_table_slots)
    : hot_threshold_(hot_threshold > 0ULL ? hot_threshold : 1ULL),
      func_slots_(RoundUpPowerOfTwo(function_table_slots, 64U)),
      indirect_slots_(RoundUpPowerOfTwo(indirect_table_slots, 64U)) {
  func_slot_mask_ = func_slots_.size() - 1U;
  indirect_slot_mask_ = indirect_slots_.size() - 1U;
}

std::size_t CfgProfiler::FindOrClaimFunctionSlot(std::uint32_t guest_addr) noexcept {
  if (guest_addr == 0U || func_slots_.empty()) {
    return func_slots_.size();
  }
  const std::size_t start = HashGuestAddr(guest_addr, func_slot_mask_);
  const std::size_t capacity = func_slots_.size();
  for (std::size_t probe = 0U; probe < capacity; ++probe) {
    const std::size_t idx = (start + probe) & func_slot_mask_;
    auto& slot = func_slots_[idx];
    std::uint32_t existing = slot.guest_addr.load(std::memory_order_acquire);
    if (existing == guest_addr) {
      return idx;
    }
    if (existing == 0U) {
      if (slot.guest_addr.compare_exchange_strong(existing, guest_addr, std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
        return idx;
      }
      if (existing == guest_addr) {
        return idx;
      }
    }
  }
  return capacity;
}

std::size_t CfgProfiler::FindFunctionSlot(std::uint32_t guest_addr) const noexcept {
  if (guest_addr == 0U || func_slots_.empty()) {
    return func_slots_.size();
  }
  const std::size_t start = HashGuestAddr(guest_addr, func_slot_mask_);
  const std::size_t capacity = func_slots_.size();
  for (std::size_t probe = 0U; probe < capacity; ++probe) {
    const std::size_t idx = (start + probe) & func_slot_mask_;
    const std::uint32_t existing = func_slots_[idx].guest_addr.load(std::memory_order_acquire);
    if (existing == guest_addr) {
      return idx;
    }
    if (existing == 0U) {
      return capacity;
    }
  }
  return capacity;
}

std::size_t CfgProfiler::FindOrClaimIndirectSlot(std::uint32_t site_addr) noexcept {
  if (site_addr == 0U || indirect_slots_.empty()) {
    return indirect_slots_.size();
  }
  const std::size_t start = HashGuestAddr(site_addr, indirect_slot_mask_);
  const std::size_t capacity = indirect_slots_.size();
  for (std::size_t probe = 0U; probe < capacity; ++probe) {
    const std::size_t idx = (start + probe) & indirect_slot_mask_;
    auto& slot = indirect_slots_[idx];
    std::uint32_t existing = slot.site_addr.load(std::memory_order_acquire);
    if (existing == site_addr) {
      return idx;
    }
    if (existing == 0U) {
      if (slot.site_addr.compare_exchange_strong(existing, site_addr, std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
        return idx;
      }
      if (existing == site_addr) {
        return idx;
      }
    }
  }
  return capacity;
}

std::size_t CfgProfiler::FindIndirectSlot(std::uint32_t site_addr) const noexcept {
  if (site_addr == 0U || indirect_slots_.empty()) {
    return indirect_slots_.size();
  }
  const std::size_t start = HashGuestAddr(site_addr, indirect_slot_mask_);
  const std::size_t capacity = indirect_slots_.size();
  for (std::size_t probe = 0U; probe < capacity; ++probe) {
    const std::size_t idx = (start + probe) & indirect_slot_mask_;
    const std::uint32_t existing = indirect_slots_[idx].site_addr.load(std::memory_order_acquire);
    if (existing == site_addr) {
      return idx;
    }
    if (existing == 0U) {
      return capacity;
    }
  }
  return capacity;
}

std::uint64_t CfgProfiler::RecordFunctionEntry(std::uint32_t guest_addr) noexcept {
  if (guest_addr == 0U) {
    return 0ULL;
  }
  const std::size_t idx = FindOrClaimFunctionSlot(guest_addr);
  if (idx >= func_slots_.size()) {
    return 0ULL;
  }
  total_entries_.fetch_add(1ULL, std::memory_order_relaxed);
  return func_slots_[idx].exec_count.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
}

void CfgProfiler::RecordIndirectTarget(std::uint32_t site_addr, std::uint32_t target_addr) {
  if (site_addr == 0U || target_addr == 0U) {
    return;
  }
  total_indirect_.fetch_add(1ULL, std::memory_order_relaxed);

  const std::size_t idx = FindOrClaimIndirectSlot(site_addr);
  if (idx < indirect_slots_.size()) {
    auto& slot = indirect_slots_[idx];
    for (std::size_t i = 0U; i < max_inline_indirect_targets; ++i) {
      std::uint32_t cur = slot.targets[i].load(std::memory_order_acquire);
      if (cur == target_addr) {
        return;
      }
      if (cur == 0U) {
        if (slot.targets[i].compare_exchange_strong(cur, target_addr, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
          slot.target_count.fetch_add(1U, std::memory_order_relaxed);
          return;
        }
        if (cur == target_addr) {
          return;
        }
      }
    }
  }

  // Overflow path (> max_inline_indirect_targets distinct targets or full table).
  std::scoped_lock lock(metadata_mutex_);
  auto& vec = overflow_indirect_targets_[site_addr];
  if (std::ranges::find(vec, target_addr) == vec.end()) {
    vec.push_back(target_addr);
  }
}

void CfgProfiler::RecordSwitchTable(std::uint32_t bctr_addr,
                                    std::span<const std::uint32_t> targets) {
  for (const std::uint32_t target : targets) {
    RecordIndirectTarget(bctr_addr, target);
  }
}

void CfgProfiler::RegisterFunctionBounds(std::uint32_t start_addr, std::uint32_t end_addr) {
  if (start_addr == 0U || end_addr <= start_addr) {
    return;
  }
  std::scoped_lock lock(metadata_mutex_);
  auto& cur_end = pdata_bounds_[start_addr];
  if (end_addr > cur_end) {
    cur_end = end_addr;
  }
}

void CfgProfiler::RegisterPdataFunctions(std::span<const PdataFunctionRange> ranges) {
  std::scoped_lock lock(metadata_mutex_);
  for (const auto& range : ranges) {
    if (range.start_addr == 0U || range.end_addr <= range.start_addr) {
      continue;
    }
    auto& cur_end = pdata_bounds_[range.start_addr];
    if (range.end_addr > cur_end) {
      cur_end = range.end_addr;
    }
  }
}

void CfgProfiler::MarkCompiled(std::uint32_t guest_addr) noexcept {
  const std::size_t idx = FindOrClaimFunctionSlot(guest_addr);
  if (idx < func_slots_.size()) {
    func_slots_[idx].compiled_flag.store(1U, std::memory_order_release);
  }
}

void CfgProfiler::ClearCompiledMark(std::uint32_t guest_addr) noexcept {
  const std::size_t idx = FindFunctionSlot(guest_addr);
  if (idx < func_slots_.size()) {
    func_slots_[idx].compiled_flag.store(0U, std::memory_order_release);
  }
}

bool CfgProfiler::IsCompiled(std::uint32_t guest_addr) const noexcept {
  const std::size_t idx = FindFunctionSlot(guest_addr);
  if (idx >= func_slots_.size()) {
    return false;
  }
  return func_slots_[idx].compiled_flag.load(std::memory_order_acquire) != 0U;
}

std::uint64_t CfgProfiler::GetExecutionCount(std::uint32_t guest_addr) const noexcept {
  const std::size_t idx = FindFunctionSlot(guest_addr);
  if (idx >= func_slots_.size()) {
    return 0ULL;
  }
  return func_slots_[idx].exec_count.load(std::memory_order_relaxed);
}

std::uint32_t CfgProfiler::LookupFunctionEnd(std::uint32_t start_addr) const {
  std::scoped_lock lock(metadata_mutex_);
  const auto it = pdata_bounds_.find(start_addr);
  return it != pdata_bounds_.end() ? it->second : 0U;
}

std::vector<std::uint32_t> CfgProfiler::GetObservedIndirectTargets(std::uint32_t site_addr) const {
  std::vector<std::uint32_t> targets;
  const std::size_t idx = FindIndirectSlot(site_addr);
  if (idx < indirect_slots_.size()) {
    const auto& slot = indirect_slots_[idx];
    for (std::size_t i = 0U; i < max_inline_indirect_targets; ++i) {
      const std::uint32_t t = slot.targets[i].load(std::memory_order_acquire);
      if (t != 0U) {
        targets.push_back(t);
      }
    }
  }
  {
    std::scoped_lock lock(metadata_mutex_);
    if (const auto it = overflow_indirect_targets_.find(site_addr);
        it != overflow_indirect_targets_.end()) {
      targets.insert(targets.end(), it->second.begin(), it->second.end());
    }
  }
  std::ranges::sort(targets);
  const auto [first, last] = std::ranges::unique(targets);
  targets.erase(first, last);
  return targets;
}

std::vector<ObservedIndirectSite> CfgProfiler::GetIndirectTargetsInRange(
    std::uint32_t start_addr, std::uint32_t end_addr) const {
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> grouped;

  const auto in_range = [&](std::uint32_t addr) noexcept -> bool {
    if (end_addr > start_addr) {
      return addr >= start_addr && addr < end_addr;
    }
    return addr == start_addr;
  };

  for (const auto& slot : indirect_slots_) {
    const std::uint32_t site = slot.site_addr.load(std::memory_order_acquire);
    if (site == 0U || !in_range(site)) {
      continue;
    }
    auto& dst = grouped[site];
    for (std::size_t i = 0U; i < max_inline_indirect_targets; ++i) {
      const std::uint32_t t = slot.targets[i].load(std::memory_order_acquire);
      if (t != 0U) {
        dst.push_back(t);
      }
    }
  }

  {
    std::scoped_lock lock(metadata_mutex_);
    for (const auto& [site, vec] : overflow_indirect_targets_) {
      if (!in_range(site)) {
        continue;
      }
      auto& dst = grouped[site];
      dst.insert(dst.end(), vec.begin(), vec.end());
    }
  }

  std::vector<ObservedIndirectSite> result;
  result.reserve(grouped.size());
  for (auto& [site, targets] : grouped) {
    std::ranges::sort(targets);
    const auto [first, last] = std::ranges::unique(targets);
    targets.erase(first, last);
    if (!targets.empty()) {
      result.push_back(ObservedIndirectSite{.site_addr = site, .targets = std::move(targets)});
    }
  }
  std::ranges::sort(result, {}, &ObservedIndirectSite::site_addr);
  return result;
}

std::vector<HotFunctionCandidate> CfgProfiler::CollectHotCandidates(std::size_t max_count) const {
  if (max_count == 0U) {
    return {};
  }

  const std::uint64_t threshold = HotThreshold();
  std::vector<HotFunctionCandidate> candidates;

  for (const auto& slot : func_slots_) {
    const std::uint32_t addr = slot.guest_addr.load(std::memory_order_acquire);
    if (addr == 0U) {
      continue;
    }
    if (slot.compiled_flag.load(std::memory_order_acquire) != 0U) {
      continue;
    }
    const std::uint64_t count = slot.exec_count.load(std::memory_order_relaxed);
    if (count < threshold) {
      continue;
    }
    candidates.push_back(HotFunctionCandidate{
        .guest_addr = addr,
        .guest_end_addr = 0U,
        .execution_count = count,
        .indirect_sites = {},
    });
  }

  std::ranges::sort(candidates, [](const HotFunctionCandidate& a, const HotFunctionCandidate& b) {
    if (a.execution_count != b.execution_count) {
      return a.execution_count > b.execution_count;
    }
    return a.guest_addr < b.guest_addr;
  });

  if (candidates.size() > max_count) {
    candidates.resize(max_count);
  }

  // Attach .pdata bounds and merged indirect/switch targets.
  for (auto& candidate : candidates) {
    candidate.guest_end_addr = LookupFunctionEnd(candidate.guest_addr);
    candidate.indirect_sites =
        GetIndirectTargetsInRange(candidate.guest_addr, candidate.guest_end_addr);
  }

  return candidates;
}

CfgProfilerStats CfgProfiler::Stats() const {
  CfgProfilerStats stats{};
  stats.total_entries_recorded = total_entries_.load(std::memory_order_relaxed);
  stats.total_indirect_records = total_indirect_.load(std::memory_order_relaxed);
  const std::uint64_t threshold = HotThreshold();

  for (const auto& slot : func_slots_) {
    if (slot.guest_addr.load(std::memory_order_acquire) == 0U) {
      continue;
    }
    ++stats.tracked_functions;
    if (slot.exec_count.load(std::memory_order_relaxed) >= threshold) {
      ++stats.hot_functions;
    }
    if (slot.compiled_flag.load(std::memory_order_acquire) != 0U) {
      ++stats.compiled_functions;
    }
  }

  for (const auto& slot : indirect_slots_) {
    if (slot.site_addr.load(std::memory_order_acquire) != 0U) {
      ++stats.tracked_indirect_sites;
    }
  }

  std::scoped_lock lock(metadata_mutex_);
  stats.registered_pdata_ranges = pdata_bounds_.size();
  return stats;
}

void CfgProfiler::Reset() {
  total_entries_.store(0ULL, std::memory_order_relaxed);
  total_indirect_.store(0ULL, std::memory_order_relaxed);
  for (auto& slot : func_slots_) {
    slot.guest_addr.store(0U, std::memory_order_relaxed);
    slot.compiled_flag.store(0U, std::memory_order_relaxed);
    slot.exec_count.store(0ULL, std::memory_order_relaxed);
  }
  for (auto& slot : indirect_slots_) {
    slot.site_addr.store(0U, std::memory_order_relaxed);
    slot.target_count.store(0U, std::memory_order_relaxed);
    for (auto& t : slot.targets) {
      t.store(0U, std::memory_order_relaxed);
    }
  }
  std::scoped_lock lock(metadata_mutex_);
  pdata_bounds_.clear();
  overflow_indirect_targets_.clear();
}

}  // namespace xmetal::cpu::aot
