// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/ppc_frontend.h"

#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/hir/hir_opcodes.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_decoder.h"

#include "ppc_emit_internal.h"

#include <cstdio>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xello::cpu::ppc {

namespace {

[[nodiscard]] bool IsEffectiveHirTerminator(const hir::HIRInstr* instr) noexcept {
  if (instr == nullptr) {
    return false;
  }
  if (instr->Info().IsTerminator()) {
    return true;
  }
  return instr->Info().IsCall() &&
         hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);
}

[[nodiscard]] bool CurrentBlockEndedWithTerminator(const hir::HIRBuilder& builder) noexcept {
  const hir::HIRBlock* cur = builder.CurrentBlock();
  if (cur == nullptr) {
    // Builder clears current_block_ immediately upon emitting a terminator (Branch/BranchTrue/
    // BranchFalse/Return/Trap/NoReturn Call), so inspect the module's last block.
    const hir::HIRBlock* last = builder.Module().LastBlock();
    if (last == nullptr || last->instr_tail == nullptr) {
      return false;
    }
    const hir::HIRInstr* tail = last->instr_tail;
    // Conditional branches end the current block in HIRBuilder, but STILL need a fallthrough!
    if (tail->opcode == hir::Opcode::kBranchTrue || tail->opcode == hir::Opcode::kBranchFalse) {
      return false;
    }
    return IsEffectiveHirTerminator(tail);
  }
  return IsEffectiveHirTerminator(cur->instr_tail);
}

[[nodiscard]] bool EmitSingleInstruction(detail::PpcEmitContext& ctx, const DecodedInstr& instr) {
  switch (OpcodeCategory(instr.opcode)) {
    case PpcOpcodeCategory::kUnknown:
      return false;
    case PpcOpcodeCategory::kBranch:
    case PpcOpcodeCategory::kTrap:
      return detail::EmitControlInstruction(ctx, instr);
    case PpcOpcodeCategory::kSystem:
      if (instr.opcode == PpcOpcode::kSc || instr.opcode == PpcOpcode::kRfid) {
        return detail::EmitControlInstruction(ctx, instr);
      }
      return detail::EmitAluInstruction(ctx, instr);
    case PpcOpcodeCategory::kCr:
    case PpcOpcodeCategory::kIntegerAlu:
    case PpcOpcodeCategory::kIntegerMulDiv:
    case PpcOpcodeCategory::kIntegerCompare:
    case PpcOpcodeCategory::kIntegerShiftRotate:
      return detail::EmitAluInstruction(ctx, instr);
    case PpcOpcodeCategory::kLoadStore:
    case PpcOpcodeCategory::kAtomic:
    case PpcOpcodeCategory::kCacheSync:
      return detail::EmitMemoryInstruction(ctx, instr);
    case PpcOpcodeCategory::kFpu:
    case PpcOpcodeCategory::kFpuCompare:
    case PpcOpcodeCategory::kFpscr:
      return detail::EmitFpuInstruction(ctx, instr);
    case PpcOpcodeCategory::kAltiVec:
    case PpcOpcodeCategory::kAltiVecLoadStore:
    case PpcOpcodeCategory::kVmx128:
    case PpcOpcodeCategory::kVmx128LoadStore:
      return detail::EmitVmx128Instruction(ctx, instr);
  }
  return false;
}

[[nodiscard]] std::string FormatBlockLabelName(std::uint32_t addr) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "loc_%08X", addr);
  return {buf};
}

[[nodiscard]] std::string FormatFunctionName(std::uint32_t addr) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "sub_%08X", addr);
  return {buf};
}

template <typename ReadWordFn>
PpcTranslateResult TranslateCfgImpl(const PpcFunctionCfg& cfg, ReadWordFn&& read_word,
                                    hir::HIRBuilder& builder, const PpcFrontendOptions& options,
                                    bool slice_mode) {
  PpcTranslateResult result{};
  result.entry_address = cfg.start_addr;

  if (cfg.blocks.empty()) {
    result.error = "CFG contains no reachable basic blocks";
    return result;
  }

  builder.Reset();
  builder.SetFunctionName(FormatFunctionName(cfg.start_addr));
  builder.SetGuestRange(cfg.start_addr, cfg.end_addr);

  // Pre-allocate one HIRLabel per CFG basic block so forward and backward branches resolve cleanly.
  std::unordered_map<std::uint32_t, hir::HIRLabel*> block_labels;
  block_labels.reserve(cfg.blocks.size());
  for (const PpcBasicBlock& blk : cfg.blocks) {
    builder.SetGuestPc(blk.start_addr);
    hir::HIRLabel* label = builder.NewLabel(FormatBlockLabelName(blk.start_addr));
    block_labels.emplace(blk.start_addr, label);
  }

  std::unordered_map<std::uint32_t, const PpcSwitchTable*> switch_tables;
  switch_tables.reserve(cfg.switch_tables.size());
  for (const PpcSwitchTable& sw : cfg.switch_tables) {
    switch_tables.emplace(sw.bctr_addr, &sw);
  }

  detail::PpcEmitContext ctx(builder, block_labels, switch_tables, slice_mode);

  // Emit blocks in CFG order, starting with the entry block (`cfg.start_addr`) first so block 0
  // in the HIRModule is ALWAYS the function entry point even if a branch targets a lower address!
  std::vector<const PpcBasicBlock*> ordered_blocks;
  ordered_blocks.reserve(cfg.blocks.size());
  const PpcBasicBlock* entry_block = nullptr;
  for (const PpcBasicBlock& blk : cfg.blocks) {
    if (blk.start_addr == cfg.start_addr) {
      entry_block = &blk;
      break;
    }
  }
  if (entry_block != nullptr) {
    ordered_blocks.push_back(entry_block);
  }
  for (const PpcBasicBlock& blk : cfg.blocks) {
    if (&blk != entry_block) {
      ordered_blocks.push_back(&blk);
    }
  }

  std::unordered_set<std::uint32_t> switch_target_pcs;
  for (const PpcSwitchTable& sw : cfg.switch_tables) {
    for (const std::uint32_t target : sw.targets) {
      switch_target_pcs.insert(target);
    }
  }

  // [S7-CPU-04]: Identify linked calls and loop PC spans so non-loop interior branch targets
  // (e.g. MSVC SEH __except / continuation labels) and explicit .pdata `extra_unwind_targets`
  // register as kLocalUnwindTarget labels without inhibiting hot-loop FPCR/LICM optimizations.
  bool has_linked_calls = false;
  for (const PpcCfgEdge& e : cfg.edges) {
    if (e.kind == PpcCfgEdgeKind::kExternalCall) {
      has_linked_calls = true;
      break;
    }
  }
  std::vector<std::pair<std::uint32_t, std::uint32_t>> loop_spans;
  for (const PpcCfgEdge& e : cfg.edges) {
    if ((e.kind == PpcCfgEdgeKind::kUnconditionalBranch ||
         e.kind == PpcCfgEdgeKind::kConditionalBranch) &&
        e.from_block_start >= e.to_addr) {
      loop_spans.emplace_back(e.to_addr, e.from_block_start);
    }
  }
  if (!has_linked_calls || loop_spans.empty()) {
    for (const PpcBasicBlock& blk : cfg.blocks) {
      for (std::uint32_t pc = blk.start_addr; pc < blk.end_addr; pc += 4U) {
        const DecodedInstr insn = DecodeInstruction(read_word(pc), pc);
        if (insn.lk_bit && ((insn.opcode == PpcOpcode::kB && insn.branch_target != pc + 4U) ||
                            insn.opcode == PpcOpcode::kBc || insn.opcode == PpcOpcode::kBclr ||
                            insn.opcode == PpcOpcode::kBcctr)) {
          has_linked_calls = true;
        }
        if (!insn.lk_bit && (insn.opcode == PpcOpcode::kB || insn.opcode == PpcOpcode::kBc) &&
            insn.branch_target <= pc && block_labels.contains(insn.branch_target)) {
          loop_spans.emplace_back(insn.branch_target, blk.start_addr);
        }
      }
    }
  }
  auto is_in_loop_span = [&](std::uint32_t addr) noexcept -> bool {
    for (const auto& [lo, hi] : loop_spans) {
      if (addr >= lo && addr <= hi) {
        return true;
      }
    }
    return false;
  };
  std::unordered_set<std::uint32_t> extra_unwind_set(
      options.scan_options.extra_unwind_targets.begin(),
      options.scan_options.extra_unwind_targets.end());

  std::uint32_t emitted_insns = 0U;
  for (std::size_t bi = 0U; bi < ordered_blocks.size(); ++bi) {
    const PpcBasicBlock& blk = *ordered_blocks[bi];
    builder.SetGuestPc(blk.start_addr);
    builder.MarkLabel(block_labels.at(blk.start_addr));
    if (extra_unwind_set.contains(blk.start_addr) ||
        (has_linked_calls && bi > 0U && !switch_target_pcs.contains(blk.start_addr) &&
         !is_in_loop_span(blk.start_addr))) {
      ctx.EmitLocalUnwindTarget(blk.start_addr);
    }

    for (std::uint32_t pc = blk.start_addr; pc < blk.end_addr; pc += 4U) {
      builder.SetGuestPc(pc);
      const std::uint32_t raw = read_word(pc);
      const DecodedInstr instr = DecodeInstruction(raw, pc);
      if (options.enable_trace) {
        builder.Comment(Disassemble(instr));
      }
      if (!EmitSingleInstruction(ctx, instr)) {
        result.unimplemented_opcodes.push_back(raw);
      }
      ++emitted_insns;
    }

    // Ensure every block that did not end with an unconditional HIR terminator either falls
    // through cleanly to its sequential target block or terminates explicitly for HIRValidator.
    if (!CurrentBlockEndedWithTerminator(builder)) {
      builder.SetGuestPc(blk.end_addr);
      hir::HIRLabel* fallthrough_label = ctx.FindBlockLabel(blk.end_addr);
      if (fallthrough_label != nullptr) {
        const bool next_is_fallthrough = (bi + 1U < ordered_blocks.size()) &&
                                         (ordered_blocks[bi + 1U]->start_addr == blk.end_addr);
        if (!next_is_fallthrough) {
          builder.Branch(fallthrough_label);
        }
      } else if (slice_mode) {
        builder.Return();
      } else {
        builder.Call(blk.end_addr, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
      }
    }
  }

  builder.SetGuestPc(cfg.start_addr);
  detail::EmitLocalUnwindDispatch(ctx);

  builder.Finalize();
  result.instruction_count = emitted_insns;
  result.block_count = builder.Module().BlockCount();

  if (!result.unimplemented_opcodes.empty()) {
    result.ok = false;
    result.error = "Encountered " + std::to_string(result.unimplemented_opcodes.size()) +
                   " unimplemented PPC opcode(s)";
    return result;
  }

  if (options.validate_hir) {
    const hir::ValidationResult pre_val = hir::HIRValidator::Validate(builder.Module());
    if (!pre_val.valid) {
      result.ok = false;
      result.error = pre_val.errors.empty() ? "HIR validation failed" : pre_val.errors.front();
      return result;
    }
  }

  if (options.optimize) {
    const hir::CompilerOptions comp_opts = PpcFrontend::MakeCompilerOptions(options);
    const hir::PassRunResult pass_res =
        hir::PassManager::RunDefaultPipeline(builder.Module(), comp_opts);
    if (!pass_res.ok) {
      result.ok = false;
      result.error = "HIR pass '" + std::string(pass_res.failed_pass) + "' failed";
      if (!pass_res.validation_failure.errors.empty()) {
        result.error += ": " + pass_res.validation_failure.errors.front();
      }
      return result;
    }
    result.block_count = builder.Module().BlockCount();

    if (options.validate_hir) {
      const hir::ValidationResult post_val = hir::HIRValidator::Validate(builder.Module());
      if (!post_val.valid) {
        result.ok = false;
        result.error = post_val.errors.empty() ? "Post-optimization HIR validation failed"
                                               : post_val.errors.front();
        return result;
      }
    }
  }

  result.ok = true;
  return result;
}

[[nodiscard]] PpcFunctionCfg BuildSliceCfg(
    std::span<const std::uint32_t> instructions, std::uint32_t base_pc,
    std::span<const std::uint32_t> extra_unwind_targets = {}) {
  PpcFunctionCfg cfg{};
  cfg.start_addr = base_pc;
  const std::uint64_t span_bytes = static_cast<std::uint64_t>(instructions.size()) * 4ULL;
  cfg.end_addr = base_pc + static_cast<std::uint32_t>(span_bytes);

  if (instructions.empty() || (base_pc & 3U) != 0U) {
    return cfg;
  }

  const auto in_slice = [&](std::uint32_t addr) noexcept -> bool {
    if ((addr & 3U) != 0U || addr < base_pc) {
      return false;
    }
    const std::uint64_t delta =
        static_cast<std::uint64_t>(addr) - static_cast<std::uint64_t>(base_pc);
    return delta < span_bytes;
  };

  std::map<std::uint32_t, DecodedInstr> decoded;
  std::set<std::uint32_t> block_starts;
  std::set<std::uint32_t> visited;
  std::queue<std::uint32_t> worklist;

  const auto enqueue = [&](std::uint32_t target) {
    if (!in_slice(target)) {
      return;
    }
    block_starts.insert(target);
    if (visited.insert(target).second) {
      worklist.push(target);
    }
  };

  enqueue(base_pc);
  for (const std::uint32_t target : extra_unwind_targets) {
    enqueue(target);
  }

  while (!worklist.empty()) {
    std::uint32_t pc = worklist.front();
    worklist.pop();

    while (in_slice(pc)) {
      if (decoded.contains(pc)) {
        block_starts.insert(pc);
        break;
      }
      const auto idx = static_cast<std::size_t>((pc - base_pc) / 4U);
      const std::uint32_t raw = instructions[idx];
      const DecodedInstr insn = DecodeInstruction(raw, pc);
      decoded.emplace(pc, insn);

      if (!insn.IsValid()) {
        cfg.unknown_opcodes.push_back(PpcUnknownOpcodeRecord{.pc = pc, .raw = raw});
      }

      const std::uint32_t next_pc = pc + 4U;
      if (insn.opcode == PpcOpcode::kB && insn.lk_bit) {
        pc = next_pc;
        continue;
      }
      if (!insn.is_terminator) {
        pc = next_pc;
        continue;
      }

      if (insn.opcode == PpcOpcode::kB) {
        if (in_slice(insn.branch_target)) {
          enqueue(insn.branch_target);
        }
      } else if (insn.opcode == PpcOpcode::kBc) {
        if (insn.lk_bit) {
          if (in_slice(next_pc)) {
            enqueue(next_pc);
          }
        } else if (insn.IsUnconditionalBranch()) {
          if (in_slice(insn.branch_target)) {
            enqueue(insn.branch_target);
          }
        } else {
          if (in_slice(insn.branch_target)) {
            enqueue(insn.branch_target);
          }
          if (in_slice(next_pc)) {
            enqueue(next_pc);
          }
        }
      } else if (insn.opcode == PpcOpcode::kBclr || insn.opcode == PpcOpcode::kBcctr) {
        if (!insn.IsUnconditionalBranch() && in_slice(next_pc)) {
          enqueue(next_pc);
        }
      }
      break;
    }
  }

  cfg.instruction_count = static_cast<std::uint32_t>(decoded.size());
  auto it = decoded.begin();
  while (it != decoded.end()) {
    PpcBasicBlock blk{};
    blk.start_addr = it->first;
    std::uint32_t expected_pc = blk.start_addr;

    while (it != decoded.end() && it->first == expected_pc) {
      if (it->first != blk.start_addr && block_starts.contains(it->first)) {
        break;
      }
      const DecodedInstr& insn = it->second;
      ++blk.instruction_count;
      if (!insn.IsValid()) {
        blk.has_unknown_opcode = true;
      }
      expected_pc = it->first + 4U;
      ++it;
      if (insn.is_terminator) {
        blk.ends_with_terminator = true;
        break;
      }
    }
    blk.end_addr = expected_pc;
    cfg.blocks.push_back(blk);
  }

  return cfg;
}

}  // namespace

hir::CompilerOptions PpcFrontend::MakeCompilerOptions(const PpcFrontendOptions& options) noexcept {
  hir::CompilerOptions comp_opts{};
  comp_opts.store_all_context_values = options.store_all_context_values;
  // Register Xenon PPC64 stack pointer (r1) and KPCR/TLS pointer (r13) as ABI-guaranteed
  // virtual-low bases. Do NOT unconditionally tag r2 (TOC/SDA), as leaf/custom code may reuse r2
  // as scratch or hold physical-mirror pointers (C-5).
  comp_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(OffsetOfGpr(1U)));
  comp_opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(OffsetOfGpr(13U)));
  // Register 1-bit XER boolean flag slots for HIR CrBitAndBranchFoldingPass.
  comp_opts.AddKnownBooleanContextOffset(static_cast<std::uint32_t>(OffsetOfXerSo()));
  comp_opts.AddKnownBooleanContextOffset(static_cast<std::uint32_t>(OffsetOfXerOv()));
  comp_opts.AddKnownBooleanContextOffset(static_cast<std::uint32_t>(OffsetOfXerCa()));
  return comp_opts;
}

PpcTranslateResult PpcFrontend::TranslateFunction(const memory::Memory& memory,
                                                  std::uint32_t start_addr, std::uint32_t end_addr,
                                                  hir::HIRBuilder& builder,
                                                  const PpcFrontendOptions& options) {
  const PpcFunctionCfg cfg = ScanFunction(memory, start_addr, end_addr, options.scan_options);
  return TranslateCfgImpl(
      cfg, [&](std::uint32_t pc) { return memory.Read<std::uint32_t>(pc); }, builder, options,
      /*slice_mode=*/false);
}

PpcTranslateResult PpcFrontend::TranslateInstructionSlice(
    std::span<const std::uint32_t> be_instructions, std::uint32_t base_pc, hir::HIRBuilder& builder,
    const PpcFrontendOptions& options) {
  const PpcFunctionCfg cfg =
      BuildSliceCfg(be_instructions, base_pc, options.scan_options.extra_unwind_targets);
  return TranslateCfgImpl(
      cfg,
      [&](std::uint32_t pc) {
        const auto idx = static_cast<std::size_t>((pc - base_pc) / 4U);
        return be_instructions[idx];
      },
      builder, options, /*slice_mode=*/true);
}

}  // namespace xello::cpu::ppc
