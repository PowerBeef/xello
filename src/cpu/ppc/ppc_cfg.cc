// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/ppc_cfg.h"

#include "xello/cpu/ppc/ppc_decoder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <unordered_map>
#include <vector>

namespace xello::cpu::ppc {

namespace {

[[nodiscard]] bool IsGuestRangeReadable(const memory::Memory& mem, std::uint32_t addr,
                                        std::uint32_t size) noexcept {
  if (!mem.IsInitialized() || size == 0U || addr > (0xFFFFFFFFU - size)) {
    return false;
  }
  const auto check_page = [&](std::uint32_t page_addr) noexcept {
    if (memory::Memory::IsPhysicalMirrorAddress(page_addr)) {
      return page_addr < 0xFFFFF000U;
    }
    return mem.shadow_page_table().LoadAddress(page_addr).IsReadable();
  };
  const std::uint32_t end_byte = addr + size - 1U;
  return check_page(addr) && check_page(end_byte);
}

[[nodiscard]] bool IsAlignedCodeAddr(std::uint32_t addr) noexcept {
  return (addr & 3U) == 0U;
}

// Lightweight symbolic register value tracker for recovering Xbox 360 MSVC switch/jump tables
// feeding `mtctr rT` + `bctr`.
struct SymVal {
  enum class Kind : std::uint8_t {
    kUnknown = 0U,
    kConst,
    kHighConst,   // Result of lis rD, imm (upper 16 bits known)
    kIndex,       // Switch index register (optionally shifted left)
    kTableLoad,   // Loaded from table_addr + index * entry_size (optionally shifted)
    kJumpTarget,  // base_addr + (table_load << shift) or base_addr + (index << stride_shift)
  };

  Kind kind = Kind::kUnknown;
  std::uint32_t const_val = 0U;
  std::uint32_t table_addr = 0U;
  std::uint32_t base_addr = 0U;
  std::uint8_t entry_size = 0U;
  std::uint8_t shift = 0U;
  bool sign_extend = false;
  std::uint8_t index_reg = 0xFFU;
};

struct SwitchBoundInfo {
  std::uint8_t index_reg = 0xFFU;
  std::uint32_t max_entries = 0U;
};

// Reconstructs a candidate switch table by symbolically executing the instructions leading up to
// `bctr` across the current block and, if present, its immediate predecessor block (where MSVC
// places the `cmplwi` + `bgt`/`ble` range check).
std::optional<PpcSwitchTable> TryDetectSwitchTable(const memory::Memory& mem,
                                                   const std::vector<DecodedInstr>& trace_insns,
                                                   std::uint32_t bctr_addr,
                                                   std::uint32_t func_start, std::uint32_t func_end,
                                                   std::uint32_t max_switch_entries) {
  std::array<SymVal, 32> regs{};
  SymVal ctr_val{};
  std::array<SwitchBoundInfo, 8> cr_bounds{};
  std::optional<SwitchBoundInfo> active_bound;

  const auto is_const_kind = [](const SymVal& v) noexcept {
    return v.kind == SymVal::Kind::kConst || v.kind == SymVal::Kind::kHighConst;
  };

  for (const DecodedInstr& insn : trace_insns) {
    switch (insn.opcode) {
      case PpcOpcode::kAddis: {
        const auto hi = static_cast<std::uint32_t>(insn.simm) << 16U;
        if (insn.ra == 0U) {
          regs[insn.rd] = SymVal{.kind = SymVal::Kind::kHighConst, .const_val = hi};
        } else if (is_const_kind(regs[insn.ra])) {
          regs[insn.rd] =
              SymVal{.kind = SymVal::Kind::kConst, .const_val = regs[insn.ra].const_val + hi};
        } else {
          regs[insn.rd] = {};
        }
        break;
      }

      case PpcOpcode::kAddi: {
        const auto imm = static_cast<std::uint32_t>(insn.simm);
        if (insn.ra == 0U) {
          regs[insn.rd] = SymVal{.kind = SymVal::Kind::kConst, .const_val = imm};
        } else if (is_const_kind(regs[insn.ra])) {
          regs[insn.rd] =
              SymVal{.kind = SymVal::Kind::kConst, .const_val = regs[insn.ra].const_val + imm};
        } else {
          // Index bias (e.g. `addi rIdx, rRaw, -min_case`) produces a fresh switch index.
          regs[insn.rd] = SymVal{.kind = SymVal::Kind::kIndex, .index_reg = insn.rd};
        }
        break;
      }

      case PpcOpcode::kOri: {
        if (is_const_kind(regs[insn.rs])) {
          regs[insn.ra] = SymVal{.kind = SymVal::Kind::kConst,
                                 .const_val = regs[insn.rs].const_val | insn.uimm};
        } else if (insn.uimm == 0U) {
          regs[insn.ra] = regs[insn.rs];
        } else {
          regs[insn.ra] = {};
        }
        break;
      }

      case PpcOpcode::kOr: {
        if (insn.rs == insn.rb) {
          // `mr ra, rs`
          regs[insn.ra] = regs[insn.rs];
          if (regs[insn.ra].kind == SymVal::Kind::kUnknown) {
            regs[insn.ra] = SymVal{.kind = SymVal::Kind::kIndex, .index_reg = insn.rs};
          }
        } else {
          regs[insn.ra] = {};
        }
        break;
      }

      case PpcOpcode::kCmpli:
      case PpcOpcode::kCmpi: {
        const std::uint32_t bound_imm =
            (insn.opcode == PpcOpcode::kCmpli)
                ? insn.uimm
                : (insn.simm >= 0 ? static_cast<std::uint32_t>(insn.simm) : 0U);
        if (insn.rd < 8U && bound_imm < max_switch_entries) {
          cr_bounds[insn.rd] = SwitchBoundInfo{.index_reg = insn.ra, .max_entries = bound_imm + 1U};
          if (regs[insn.ra].kind == SymVal::Kind::kUnknown) {
            regs[insn.ra] = SymVal{.kind = SymVal::Kind::kIndex, .index_reg = insn.ra};
          }
        }
        break;
      }

      case PpcOpcode::kBc: {
        const auto cr_field = static_cast<std::uint8_t>(insn.bi >> 2U);
        const auto cr_subbit = static_cast<std::uint8_t>(insn.bi & 3U);
        if (cr_field < 8U && cr_bounds[cr_field].max_entries > 0U) {
          // `bgt` / `ble` on cr_subbit == 1 (GT) means index <= N -> N + 1 entries.
          // `bge` / `blt` on cr_subbit == 0 (LT) means index < N -> N entries.
          SwitchBoundInfo bound = cr_bounds[cr_field];
          if (cr_subbit == 0U && bound.max_entries > 1U) {
            bound.max_entries -= 1U;
          }
          active_bound = bound;
        }
        break;
      }

      case PpcOpcode::kRlwinm:
      case PpcOpcode::kRldicr:
      case PpcOpcode::kRldic: {
        const SymVal& src = regs[insn.rs];
        if (src.kind == SymVal::Kind::kTableLoad && insn.sh <= 4U) {
          SymVal shifted = src;
          shifted.shift = static_cast<std::uint8_t>(shifted.shift + insn.sh);
          regs[insn.ra] = shifted;
        } else if (insn.sh <= 6U) {
          const std::uint8_t idx_reg = (src.kind == SymVal::Kind::kIndex) ? src.index_reg : insn.rs;
          const std::uint8_t total_shift = (src.kind == SymVal::Kind::kIndex)
                                               ? static_cast<std::uint8_t>(src.shift + insn.sh)
                                               : insn.sh;
          regs[insn.ra] =
              SymVal{.kind = SymVal::Kind::kIndex, .shift = total_shift, .index_reg = idx_reg};
        } else {
          regs[insn.ra] = {};
        }
        break;
      }

      case PpcOpcode::kRldicl: {
        // Zero-extension (e.g., `clrlwi` / `rldicl rA, rS, 0, 32`) preserves index or load.
        if (insn.sh == 0U) {
          regs[insn.ra] = regs[insn.rs];
          if (regs[insn.ra].kind == SymVal::Kind::kUnknown) {
            regs[insn.ra] = SymVal{.kind = SymVal::Kind::kIndex, .index_reg = insn.rs};
          }
        } else {
          regs[insn.ra] = {};
        }
        break;
      }

      case PpcOpcode::kLwzx:
      case PpcOpcode::kLhzx:
      case PpcOpcode::kLhax:
      case PpcOpcode::kLbzx: {
        const SymVal va =
            (insn.ra == 0U) ? SymVal{.kind = SymVal::Kind::kConst, .const_val = 0U} : regs[insn.ra];
        const SymVal& vb = regs[insn.rb];

        const SymVal* table_base = nullptr;
        const SymVal* index_side = nullptr;
        std::uint8_t raw_index_reg = 0xFFU;
        if (is_const_kind(va) && !is_const_kind(vb)) {
          table_base = &va;
          index_side = &vb;
          raw_index_reg = insn.rb;
        } else if (is_const_kind(vb) && !is_const_kind(va)) {
          table_base = &vb;
          index_side = &va;
          raw_index_reg = insn.ra;
        }

        if (table_base != nullptr && table_base->const_val != 0U) {
          std::uint8_t entry_size = 4U;
          bool sign_ext = false;
          if (insn.opcode == PpcOpcode::kLbzx) {
            entry_size = 1U;
          } else if (insn.opcode == PpcOpcode::kLhzx) {
            entry_size = 2U;
          } else if (insn.opcode == PpcOpcode::kLhax) {
            entry_size = 2U;
            sign_ext = true;
          }

          const std::uint8_t idx_reg =
              (index_side->kind == SymVal::Kind::kIndex) ? index_side->index_reg : raw_index_reg;
          regs[insn.rd] = SymVal{
              .kind = SymVal::Kind::kTableLoad,
              .table_addr = table_base->const_val,
              .entry_size = entry_size,
              .shift = 0U,
              .sign_extend = sign_ext,
              .index_reg = idx_reg,
          };
        } else {
          regs[insn.rd] = {};
        }
        break;
      }

      case PpcOpcode::kAdd: {
        const SymVal& va = regs[insn.ra];
        const SymVal& vb = regs[insn.rb];
        const SymVal* c_side = nullptr;
        const SymVal* dyn_side = nullptr;
        if (is_const_kind(va) && !is_const_kind(vb)) {
          c_side = &va;
          dyn_side = &vb;
        } else if (is_const_kind(vb) && !is_const_kind(va)) {
          c_side = &vb;
          dyn_side = &va;
        }
        if (c_side != nullptr && dyn_side->kind == SymVal::Kind::kTableLoad) {
          regs[insn.rd] = SymVal{
              .kind = SymVal::Kind::kJumpTarget,
              .table_addr = dyn_side->table_addr,
              .base_addr = c_side->const_val,
              .entry_size = dyn_side->entry_size,
              .shift = dyn_side->shift,
              .sign_extend = dyn_side->sign_extend,
              .index_reg = dyn_side->index_reg,
          };
        } else if (c_side != nullptr && dyn_side->kind == SymVal::Kind::kIndex &&
                   dyn_side->shift >= 2U) {
          // Computed stride jump table: `base_addr + (idx << stride_shift)`.
          regs[insn.rd] = SymVal{
              .kind = SymVal::Kind::kJumpTarget,
              .table_addr = 0U,
              .base_addr = c_side->const_val,
              .entry_size = 0U,
              .shift = dyn_side->shift,
              .index_reg = dyn_side->index_reg,
          };
        } else {
          regs[insn.rd] = {};
        }
        break;
      }

      case PpcOpcode::kMtspr: {
        if (insn.spr == 9U) {  // CTR
          ctr_val = regs[insn.rs];
        }
        break;
      }

      default: {
        // Conservatively clear destination GPR for unhandled ALU/load instructions.
        if (insn.rd < 32U && OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kBranch &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kIntegerCompare &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kFpuCompare &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kCr &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kTrap &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kFpu &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kAltiVec &&
            OpcodeCategory(insn.opcode) != PpcOpcodeCategory::kVmx128) {
          regs[insn.rd] = {};
        }
        break;
      }
    }
  }

  // Accept either direct 32-bit pointer table loads (`kTableLoad` with entry_size == 4)
  // or base-relative / stride computed jump targets (`kJumpTarget`).
  const bool is_abs_ptr_table = (ctr_val.kind == SymVal::Kind::kTableLoad &&
                                 ctr_val.entry_size == 4U && ctr_val.table_addr != 0U);
  const bool is_rel_table = (ctr_val.kind == SymVal::Kind::kJumpTarget);
  if (!is_abs_ptr_table && !is_rel_table) {
    return std::nullopt;
  }

  std::uint32_t entry_limit = max_switch_entries;
  if (active_bound.has_value() && active_bound->max_entries > 0U) {
    entry_limit = std::min(entry_limit, active_bound->max_entries);
  } else if (ctr_val.entry_size == 0U) {
    // Computed stride jump tables require a known bound to avoid fabricating bogus targets.
    return std::nullopt;
  }

  PpcSwitchTable table{};
  table.bctr_addr = bctr_addr;
  table.table_addr = ctr_val.table_addr;
  table.base_addr = is_abs_ptr_table ? 0U : ctr_val.base_addr;
  table.entry_size = ctr_val.entry_size;
  table.shift = ctr_val.shift;

  for (std::uint32_t i = 0U; i < entry_limit; ++i) {
    std::uint32_t target = 0U;
    if (table.entry_size == 0U) {
      target = table.base_addr + (i << table.shift);
    } else {
      const std::uint64_t elem_addr64 =
          static_cast<std::uint64_t>(table.table_addr) +
          (static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(table.entry_size));
      if (elem_addr64 > 0xFFFFFFFFULL - table.entry_size) {
        break;
      }
      const auto elem_addr = static_cast<std::uint32_t>(elem_addr64);
      if (!IsGuestRangeReadable(mem, elem_addr, table.entry_size)) {
        break;
      }

      if (table.entry_size == 4U) {
        const auto raw_val = mem.Read<std::uint32_t>(elem_addr);
        target = is_abs_ptr_table ? raw_val : (table.base_addr + (raw_val << table.shift));
      } else if (table.entry_size == 2U) {
        const std::int32_t disp =
            ctr_val.sign_extend ? static_cast<std::int32_t>(mem.Read<std::int16_t>(elem_addr))
                                : static_cast<std::int32_t>(mem.Read<std::uint16_t>(elem_addr));
        target = table.base_addr + (static_cast<std::uint32_t>(disp) << table.shift);
      } else {
        const std::uint32_t disp = mem.Read<std::uint8_t>(elem_addr);
        target = table.base_addr + (disp << table.shift);
      }
    }

    if (!IsAlignedCodeAddr(target) || target < func_start ||
        (func_end != 0U && target >= func_end) || !IsGuestRangeReadable(mem, target, 4U)) {
      break;
    }
    table.targets.push_back(target);
  }

  if (table.targets.empty()) {
    return std::nullopt;
  }
  return table;
}

}  // namespace

PpcFunctionCfg ScanFunction(const memory::Memory& memory, std::uint32_t start_addr,
                            std::uint32_t end_addr, const PpcScanOptions& options) {
  PpcFunctionCfg cfg{};
  cfg.start_addr = start_addr;
  cfg.end_addr = end_addr;

  if (!memory.IsInitialized() || !IsAlignedCodeAddr(start_addr) ||
      (end_addr != 0U && end_addr <= start_addr) || !IsGuestRangeReadable(memory, start_addr, 4U)) {
    return cfg;
  }

  const auto in_function = [&](std::uint32_t addr) noexcept -> bool {
    if (!IsAlignedCodeAddr(addr) || addr < start_addr) {
      return false;
    }
    if (end_addr != 0U) {
      return addr < end_addr;
    }
    const std::uint64_t max_span = static_cast<std::uint64_t>(options.max_instructions) * 4ULL;
    return (static_cast<std::uint64_t>(addr) - static_cast<std::uint64_t>(start_addr)) < max_span;
  };

  // Track decoded reachable instructions by PC, block entry points, and pending raw edges.
  std::map<std::uint32_t, DecodedInstr> decoded_insns;
  std::set<std::uint32_t> block_starts;
  std::set<std::uint32_t> visited_entries;
  std::queue<std::uint32_t> worklist;
  // Records a bounded trailing window of predecessor instructions (at most 64 insns) for
  // fallthrough/branch into an unvisited block, enabling cross-block `cmplwi` + `bgt` bound
  // recovery at `bctr` switch sites in O(B) total memory instead of O(B^2) cumulative copies.
  constexpr std::size_t k_max_switch_pred_trace_insns = 64U;
  std::unordered_map<std::uint32_t, std::vector<DecodedInstr>> pred_trace_by_entry;
  std::set<std::uint32_t> processed_bctr;

  struct RawEdge {
    std::uint32_t source_pc = 0U;
    std::uint32_t target_addr = 0U;
    PpcCfgEdgeKind kind = PpcCfgEdgeKind::kFallthrough;
  };
  std::vector<RawEdge> raw_edges;

  const auto enqueue_block = [&](std::uint32_t target,
                                 const std::vector<DecodedInstr>* pred_trace) {
    if (!in_function(target) || !IsGuestRangeReadable(memory, target, 4U)) {
      return;
    }
    block_starts.insert(target);
    if (!visited_entries.contains(target)) {
      if (pred_trace != nullptr && !pred_trace->empty() && !pred_trace_by_entry.contains(target)) {
        const std::size_t keep = std::min(pred_trace->size(), k_max_switch_pred_trace_insns);
        const auto tail_begin =
            pred_trace->end() - static_cast<std::vector<DecodedInstr>::difference_type>(keep);
        pred_trace_by_entry.emplace(target,
                                    std::vector<DecodedInstr>(tail_begin, pred_trace->end()));
      }
      visited_entries.insert(target);
      worklist.push(target);
    }
  };

  enqueue_block(start_addr, nullptr);
  for (const std::uint32_t extra_target : options.extra_unwind_targets) {
    enqueue_block(extra_target, nullptr);
  }

  while (!worklist.empty() && decoded_insns.size() < options.max_instructions) {
    const std::uint32_t entry_pc = worklist.front();
    worklist.pop();

    std::vector<DecodedInstr> trace;
    if (const auto pred_it = pred_trace_by_entry.find(entry_pc);
        pred_it != pred_trace_by_entry.end()) {
      trace = std::move(pred_it->second);
      pred_trace_by_entry.erase(pred_it);
    }

    std::uint32_t pc = entry_pc;
    while (in_function(pc) && decoded_insns.size() < options.max_instructions) {
      if (decoded_insns.contains(pc)) {
        if (pc != entry_pc) {
          // Fell through into an already-decoded instruction; ensure a block boundary exists here.
          block_starts.insert(pc);
          raw_edges.push_back(RawEdge{
              .source_pc = pc - 4U, .target_addr = pc, .kind = PpcCfgEdgeKind::kFallthrough});
        }
        break;
      }

      if (!IsGuestRangeReadable(memory, pc, 4U)) {
        break;
      }

      const auto raw = memory.Read<std::uint32_t>(pc);
      const DecodedInstr insn = DecodeInstruction(raw, pc);
      decoded_insns.emplace(pc, insn);
      trace.push_back(insn);

      if (!insn.IsValid()) {
        cfg.unknown_opcodes.push_back(PpcUnknownOpcodeRecord{.pc = pc, .raw = raw});
      }

      const std::uint32_t next_pc = pc + 4U;

      // Record external direct calls (`bl target`) without terminating the current basic block.
      if (insn.opcode == PpcOpcode::kB && insn.lk_bit) {
        if (insn.branch_target != next_pc) {
          raw_edges.push_back(RawEdge{.source_pc = pc,
                                      .target_addr = insn.branch_target,
                                      .kind = PpcCfgEdgeKind::kExternalCall});
        }
        pc = next_pc;
        continue;
      }

      if (!insn.is_terminator) {
        pc = next_pc;
        continue;
      }

      // ---- Handle block-terminating control flow ----
      if (insn.opcode == PpcOpcode::kB) {
        if (in_function(insn.branch_target)) {
          raw_edges.push_back(RawEdge{.source_pc = pc,
                                      .target_addr = insn.branch_target,
                                      .kind = PpcCfgEdgeKind::kUnconditionalBranch});
          enqueue_block(insn.branch_target, &trace);
        } else {
          raw_edges.push_back(RawEdge{.source_pc = pc,
                                      .target_addr = insn.branch_target,
                                      .kind = PpcCfgEdgeKind::kExternalTailCall});
        }
      } else if (insn.opcode == PpcOpcode::kBc) {
        const bool uncond = insn.IsUnconditionalBranch();
        if (insn.lk_bit) {
          // Conditional or unconditional branch-and-link (`bcl`): call returns to next_pc.
          if (insn.branch_target != next_pc) {
            raw_edges.push_back(RawEdge{.source_pc = pc,
                                        .target_addr = insn.branch_target,
                                        .kind = PpcCfgEdgeKind::kExternalCall});
          }
          if (in_function(next_pc)) {
            raw_edges.push_back(RawEdge{
                .source_pc = pc, .target_addr = next_pc, .kind = PpcCfgEdgeKind::kFallthrough});
            enqueue_block(next_pc, &trace);
          }
        } else if (uncond) {
          if (in_function(insn.branch_target)) {
            raw_edges.push_back(RawEdge{.source_pc = pc,
                                        .target_addr = insn.branch_target,
                                        .kind = PpcCfgEdgeKind::kUnconditionalBranch});
            enqueue_block(insn.branch_target, &trace);
          } else {
            raw_edges.push_back(RawEdge{.source_pc = pc,
                                        .target_addr = insn.branch_target,
                                        .kind = PpcCfgEdgeKind::kExternalTailCall});
          }
        } else {
          // Conditional branch (`bc`): both taken target and fallthrough are reachable.
          if (in_function(insn.branch_target)) {
            raw_edges.push_back(RawEdge{.source_pc = pc,
                                        .target_addr = insn.branch_target,
                                        .kind = PpcCfgEdgeKind::kConditionalBranch});
            enqueue_block(insn.branch_target, &trace);
          } else {
            raw_edges.push_back(RawEdge{.source_pc = pc,
                                        .target_addr = insn.branch_target,
                                        .kind = PpcCfgEdgeKind::kExternalTailCall});
          }
          if (in_function(next_pc)) {
            raw_edges.push_back(RawEdge{
                .source_pc = pc, .target_addr = next_pc, .kind = PpcCfgEdgeKind::kFallthrough});
            enqueue_block(next_pc, &trace);
          }
        }
      } else if (insn.opcode == PpcOpcode::kBclr) {
        if (!insn.IsUnconditionalBranch() && in_function(next_pc)) {
          raw_edges.push_back(RawEdge{
              .source_pc = pc, .target_addr = next_pc, .kind = PpcCfgEdgeKind::kFallthrough});
          enqueue_block(next_pc, &trace);
        }
      } else if (insn.opcode == PpcOpcode::kBcctr) {
        if (options.detect_switch_tables && !insn.lk_bit && !processed_bctr.contains(pc)) {
          processed_bctr.insert(pc);
          if (auto sw = TryDetectSwitchTable(memory, trace, pc, start_addr, end_addr,
                                             options.max_switch_entries)) {
            std::set<std::uint32_t> unique_targets;
            for (const std::uint32_t target : sw->targets) {
              if (unique_targets.insert(target).second) {
                raw_edges.push_back(RawEdge{
                    .source_pc = pc, .target_addr = target, .kind = PpcCfgEdgeKind::kSwitchTarget});
                enqueue_block(target, nullptr);
              }
            }
            cfg.switch_tables.push_back(std::move(*sw));
          }
        }
        if (!insn.IsUnconditionalBranch() && in_function(next_pc)) {
          raw_edges.push_back(RawEdge{
              .source_pc = pc, .target_addr = next_pc, .kind = PpcCfgEdgeKind::kFallthrough});
          enqueue_block(next_pc, &trace);
        }
      }
      // Unconditional traps (tw/td/twi/tdi with TO==31) and rfid have no fallthrough.
      break;
    }
  }

  // ---- Build final sorted, non-overlapping basic blocks split at every block_starts entry ----
  cfg.instruction_count = static_cast<std::uint32_t>(decoded_insns.size());
  if (decoded_insns.empty()) {
    return cfg;
  }

  std::uint32_t max_end_pc = start_addr;
  std::unordered_map<std::uint32_t, std::uint32_t> pc_to_block_start;

  auto it = decoded_insns.begin();
  while (it != decoded_insns.end()) {
    PpcBasicBlock block{};
    block.start_addr = it->first;
    std::uint32_t expected_pc = block.start_addr;

    while (it != decoded_insns.end() && it->first == expected_pc) {
      if (it->first != block.start_addr && block_starts.contains(it->first)) {
        // Previous instruction fell through into a branch target; split here.
        raw_edges.push_back(RawEdge{.source_pc = expected_pc - 4U,
                                    .target_addr = it->first,
                                    .kind = PpcCfgEdgeKind::kFallthrough});
        break;
      }
      const DecodedInstr& insn = it->second;
      pc_to_block_start.emplace(it->first, block.start_addr);
      ++block.instruction_count;
      if (!insn.IsValid()) {
        block.has_unknown_opcode = true;
      }
      expected_pc = it->first + 4U;
      ++it;
      if (insn.is_terminator) {
        block.ends_with_terminator = true;
        break;
      }
    }

    block.end_addr = expected_pc;
    max_end_pc = std::max(max_end_pc, block.end_addr);
    cfg.blocks.push_back(block);
  }

  if (cfg.end_addr == 0U || max_end_pc < cfg.end_addr) {
    cfg.end_addr = max_end_pc;
  }

  // Map raw edges onto owning basic block start addresses and deduplicate.
  struct EdgeKey {
    std::uint32_t from = 0U;
    std::uint32_t to = 0U;
    std::uint8_t kind = 0U;
    auto operator<=>(const EdgeKey&) const = default;
  };
  std::set<EdgeKey> seen_edges;
  for (const RawEdge& edge : raw_edges) {
    const auto owner_it = pc_to_block_start.find(edge.source_pc);
    if (owner_it == pc_to_block_start.end()) {
      continue;
    }
    const EdgeKey key{.from = owner_it->second,
                      .to = edge.target_addr,
                      .kind = static_cast<std::uint8_t>(edge.kind)};
    if (seen_edges.insert(key).second) {
      cfg.edges.push_back(PpcCfgEdge{
          .from_block_start = owner_it->second, .to_addr = edge.target_addr, .kind = edge.kind});
    }
  }

  return cfg;
}

}  // namespace xello::cpu::ppc
