// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/jit_symbol_table.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <sstream>

namespace xello::cpu::a64 {

namespace {

[[nodiscard]] std::string EscapeJsonString(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8U);
  for (const char ch : text) {
    switch (ch) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out.push_back(ch);
        break;
    }
  }
  return out;
}

}  // namespace

void JitSymbolTable::Register(JitSymbolEntry entry) {
  if (entry.host_pc_start == 0U || entry.host_pc_end <= entry.host_pc_start) {
    return;
  }
  std::unique_lock lock(mutex_);
  entries_.insert_or_assign(entry.host_pc_start, std::move(entry));
}

std::size_t JitSymbolTable::InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size) {
  if (size == 0U) {
    return 0U;
  }
  const std::uint64_t inv_start = guest_addr;
  const std::uint64_t inv_end = inv_start + size;
  std::size_t removed = 0U;

  std::unique_lock lock(mutex_);
  for (auto it = entries_.begin(); it != entries_.end();) {
    const std::uint64_t entry_start = it->second.GuestSpanStart();
    const std::uint64_t entry_size = it->second.guest_size > 0U ? it->second.guest_size : 4U;
    const std::uint64_t entry_end = entry_start + entry_size;
    if (entry_start < inv_end && entry_end > inv_start) {
      it = entries_.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}

std::size_t JitSymbolTable::InvalidateHostRange(std::uintptr_t host_pc_begin,
                                                std::uintptr_t host_pc_end) {
  if (host_pc_begin >= host_pc_end) {
    return 0U;
  }
  std::size_t removed = 0U;
  std::unique_lock lock(mutex_);
  auto it = entries_.lower_bound(host_pc_begin);
  if (it != entries_.begin()) {
    auto prev = std::prev(it);
    if (prev->second.host_pc_end > host_pc_begin) {
      it = prev;
    }
  }
  while (it != entries_.end() && it->second.host_pc_start < host_pc_end) {
    if (it->second.host_pc_end > host_pc_begin) {
      it = entries_.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}

std::optional<JitSymbolEntry> JitSymbolTable::LookupHostPc(std::uintptr_t host_pc) const {
  std::shared_lock lock(mutex_);
  if (entries_.empty()) {
    return std::nullopt;
  }
  auto it = entries_.upper_bound(host_pc);
  if (it == entries_.begin()) {
    return std::nullopt;
  }
  --it;
  if (host_pc >= it->second.host_pc_start && host_pc < it->second.host_pc_end) {
    return it->second;
  }
  return std::nullopt;
}

bool JitSymbolTable::DumpCrashSidecar(const std::filesystem::path& path) const {
  const std::vector<JitSymbolEntry> snapshot = Snapshot();
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }

  out << "{\n";
  out << "  \"format\": \"xello-jit-symbols-v1\",\n";
  out << "  \"entry_count\": " << snapshot.size() << ",\n";
  out << "  \"symbols\": [\n";
  for (std::size_t i = 0U; i < snapshot.size(); ++i) {
    const auto& entry = snapshot[i];
    out << std::format(
        "    {{\"host_pc_start\": \"0x{:016x}\", \"host_pc_end\": \"0x{:016x}\", "
        "\"guest_addr\": \"0x{:08x}\", \"guest_span_start\": \"0x{:08x}\", \"guest_size\": {}, "
        "\"block_hash\": \"0x{:016x}\", \"module\": \"{}\"}}{}\n",
        entry.host_pc_start, entry.host_pc_end, entry.guest_addr, entry.GuestSpanStart(),
        entry.guest_size, entry.block_hash, EscapeJsonString(entry.module_name),
        (i + 1U < snapshot.size()) ? "," : "");
  }
  out << "  ]\n";
  out << "}\n";
  return out.good();
}

std::string JitSymbolTable::FormatSummary(std::size_t max_entries) const {
  const std::vector<JitSymbolEntry> snapshot = Snapshot();
  std::ostringstream oss;
  oss << std::format("Xello JIT Symbol Table ({} entries):\n", snapshot.size());
  const std::size_t limit = std::min(snapshot.size(), max_entries);
  for (std::size_t i = 0U; i < limit; ++i) {
    const auto& e = snapshot[i];
    oss << std::format(
        "  [0x{:016x}..0x{:016x}) -> guest 0x{:08x} (+0x{:x}) hash=0x{:016x} mod={}\n",
        e.host_pc_start, e.host_pc_end, e.guest_addr, e.guest_size, e.block_hash, e.module_name);
  }
  if (snapshot.size() > limit) {
    oss << std::format("  ... ({} additional entries omitted)\n", snapshot.size() - limit);
  }
  return oss.str();
}

std::size_t JitSymbolTable::EntryCount() const {
  std::shared_lock lock(mutex_);
  return entries_.size();
}

std::vector<JitSymbolEntry> JitSymbolTable::Snapshot() const {
  std::shared_lock lock(mutex_);
  std::vector<JitSymbolEntry> copy;
  copy.reserve(entries_.size());
  for (const auto& [_, entry] : entries_) {
    copy.push_back(entry);
  }
  return copy;
}

void JitSymbolTable::Clear() {
  std::unique_lock lock(mutex_);
  entries_.clear();
}

}  // namespace xello::cpu::a64
