// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

namespace xello::cpu::a64 {

// Symbol mapping a compiled ARM64 MAP_JIT code span [host_pc_start, host_pc_end) back to its
// originating guest PPC64 function for axiom_xcsym crash sidecars and lldb-mcp inspection.
struct JitSymbolEntry {
  std::uintptr_t host_pc_start = 0U;
  std::uintptr_t host_pc_end = 0U;
  std::uint32_t guest_addr = 0U;  // Guest function entry point PC
  std::uint32_t guest_size = 0U;  // Guest span byte length starting from GuestSpanStart()
  std::uint64_t block_hash = 0U;
  std::string module_name;
  // [P2-CPU-10]: Lowest guest PC covered by this compiled unit (for XDK PGO/LTCG functions with
  // outlined basic blocks where guest_start < guest_addr). 0 defaults to guest_addr.
  std::uint32_t guest_span_start = 0U;

  [[nodiscard]] constexpr std::uint32_t GuestSpanStart() const noexcept {
    return (guest_span_start != 0U) ? guest_span_start : guest_addr;
  }
};

// Thread-safe (shared_mutex) interval map indexing compiled JIT blocks by host PC.
class JitSymbolTable {
 public:
  JitSymbolTable() = default;
  ~JitSymbolTable() = default;

  JitSymbolTable(const JitSymbolTable&) = delete;
  JitSymbolTable& operator=(const JitSymbolTable&) = delete;
  JitSymbolTable(JitSymbolTable&&) = delete;
  JitSymbolTable& operator=(JitSymbolTable&&) = delete;

  void Register(JitSymbolEntry entry);

  // Removes all entries whose guest range [guest_addr, guest_addr + guest_size) intersects
  // [guest_addr, guest_addr + size). Returns number of entries removed.
  std::size_t InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size);

  // Removes all entries whose host PC range lies within [host_pc_begin, host_pc_end).
  // Preserves all symbols outside that range (e.g. Tier-2 .xlaot / promoted symbols during a
  // Tier-1 MAP_JIT epoch flush). Returns number of entries removed.
  std::size_t InvalidateHostRange(std::uintptr_t host_pc_begin, std::uintptr_t host_pc_end);

  // O(log N) lookup returning the entry satisfying host_pc_start <= host_pc < host_pc_end.
  [[nodiscard]] std::optional<JitSymbolEntry> LookupHostPc(std::uintptr_t host_pc) const;

  // Writes a deterministic JSON crash sidecar mapping all active MAP_JIT intervals for
  // offline axiom_xcsym / crash triage.
  [[nodiscard]] bool DumpCrashSidecar(const std::filesystem::path& path) const;

  // Formats a concise LLDB-printable table of active JIT symbol intervals.
  [[nodiscard]] std::string FormatSummary(std::size_t max_entries = 64U) const;

  [[nodiscard]] std::size_t EntryCount() const;
  [[nodiscard]] std::vector<JitSymbolEntry> Snapshot() const;
  void Clear();

 private:
  mutable std::shared_mutex mutex_;
  // Keyed by host_pc_start; intervals in MAP_JIT are strictly non-overlapping.
  std::map<std::uintptr_t, JitSymbolEntry> entries_;
};

}  // namespace xello::cpu::a64
