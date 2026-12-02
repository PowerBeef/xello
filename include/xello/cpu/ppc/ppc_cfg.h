// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/memory/memory.h"

#include <cstdint>
#include <vector>

namespace xello::cpu::ppc {

enum class PpcCfgEdgeKind : std::uint8_t {
  kFallthrough = 0U,
  kUnconditionalBranch,
  kConditionalBranch,
  kSwitchTarget,
  kExternalCall,
  kExternalTailCall,
};

struct PpcCfgEdge {
  std::uint32_t from_block_start = 0U;
  std::uint32_t to_addr = 0U;
  PpcCfgEdgeKind kind = PpcCfgEdgeKind::kFallthrough;
};

struct PpcBasicBlock {
  std::uint32_t start_addr = 0U;
  std::uint32_t end_addr = 0U;  // Exclusive.
  std::uint32_t instruction_count = 0U;
  bool ends_with_terminator = false;
  bool has_unknown_opcode = false;
};

struct PpcUnknownOpcodeRecord {
  std::uint32_t pc = 0U;
  std::uint32_t raw = 0U;
};

struct PpcSwitchTable {
  std::uint32_t bctr_addr = 0U;
  std::uint32_t table_addr = 0U;  // 0 for computed-stride jump tables without memory lookup.
  std::uint32_t base_addr = 0U;   // Code base added to offset entries (0 for absolute pointers).
  std::uint8_t entry_size = 0U;   // 0 (computed stride), 1, 2, or 4 bytes.
  std::uint8_t shift = 0U;        // Left shift applied to offset entries (0 or 2).
  std::vector<std::uint32_t> targets;
};

struct PpcFunctionCfg {
  std::uint32_t start_addr = 0U;
  std::uint32_t end_addr = 0U;
  std::vector<PpcBasicBlock> blocks;  // Sorted by start_addr, non-overlapping.
  std::vector<PpcCfgEdge> edges;
  std::vector<PpcUnknownOpcodeRecord> unknown_opcodes;
  std::uint32_t instruction_count = 0U;  // Total reachable decoded instructions.
  std::vector<PpcSwitchTable> switch_tables;

  [[nodiscard]] bool HasUnknownOpcodes() const noexcept { return !unknown_opcodes.empty(); }
};

struct PpcScanOptions {
  // Maximum total reachable instructions scanned per function (safety cap for malformed code).
  std::uint32_t max_instructions = 65536U;
  // Maximum switch-table entries scanned for a single bctr jump table.
  std::uint32_t max_switch_entries = 1024U;
  // Enable Xbox 360 MSVC switch / jump-table pattern recovery at bctr sites.
  bool detect_switch_tables = true;
  // Additional intra-function entry PCs (e.g. .pdata SEH catch/finally handlers) to seed into
  // CFG scanning and expose as kLocalUnwindTarget labels ([S7-CPU-04]).
  std::vector<std::uint32_t> extra_unwind_targets;
};

// Scans a Xenon PowerPC function starting at `start_addr` bounded by `[start_addr, end_addr)`.
// If `end_addr == 0`, scans dynamically from `start_addr` up to `options.max_instructions`.
// Only follows control-flow-reachable paths (skipping inline constant pools, jump-table data,
// and unreachable padding), splits basic blocks at all intra-function branch targets, and
// detects Xbox 360 compiler switch/jump tables feeding `mtctr` + `bctr`.
[[nodiscard]] PpcFunctionCfg ScanFunction(const memory::Memory& memory, std::uint32_t start_addr,
                                          std::uint32_t end_addr,
                                          const PpcScanOptions& options = {});

}  // namespace xello::cpu::ppc
