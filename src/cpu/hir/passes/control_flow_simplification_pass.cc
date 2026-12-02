// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include <cstdint>

namespace xello::cpu::hir {

namespace {

HIRLabel* FollowTrampoline(HIRLabel* target, std::uint32_t max_hops) noexcept {
  HIRLabel* cur = target;
  for (std::uint32_t hop = 0U; hop < max_hops && cur != nullptr && cur->block != nullptr; ++hop) {
    HIRBlock* blk = cur->block;
    if (blk->instr_head == nullptr || blk->instr_head != blk->instr_tail) {
      break;
    }
    if (blk->instr_head->opcode != Opcode::kBranch) {
      break;
    }
    HIRLabel* next = blk->instr_head->src1.label;
    if (next == nullptr || next->block == blk) {
      break;
    }
    cur = next;
  }
  return cur;
}

}  // namespace

bool ControlFlowSimplificationPass::Run(HIRModule& module, const CompilerOptions& options) {
  if (module.EntryBlock() == nullptr) {
    return false;
  }

  bool any_changed = false;
  bool local_changed = true;
  ControlFlowAnalysisPass cfa;

  while (local_changed) {
    local_changed = false;
    const std::uint32_t max_hops = module.BlockCount() + 1U;

    // 1. Constant branch folding, trampoline bypass, and jump-to-next elimination.
    for (HIRBlock* b = module.EntryBlock(); b != nullptr; b = b->next) {
      HIRInstr* term = b->instr_tail;
      if (term == nullptr) {
        continue;
      }

      if (term->opcode == Opcode::kBranchTrue || term->opcode == Opcode::kBranchFalse) {
        HIRValue* cond = term->src1.value;
        HIRLabel* target = term->src2.label;
        if (cond != nullptr && cond->IsConstant()) {
          const bool cond_true = !cond->IsConstantZero();
          const bool take_branch = (term->opcode == Opcode::kBranchTrue) ? cond_true : !cond_true;
          if (take_branch) {
            term->ReplaceOpcode(Opcode::kBranch);
            term->src1.label = target;
          } else {
            term->Remove();
            term = nullptr;
          }
          module.InvalidateCfg();
          local_changed = true;
          any_changed = true;
        } else if (target != nullptr) {
          HIRLabel* resolved = FollowTrampoline(target, max_hops);
          if (resolved != target) {
            term->src2.label = resolved;
            module.InvalidateCfg();
            local_changed = true;
            any_changed = true;
          }
          if (term->src2.label != nullptr && term->src2.label->block == b->next) {
            term->Remove();
            term = nullptr;
            module.InvalidateCfg();
            local_changed = true;
            any_changed = true;
          }
        }
      }

      if (term != nullptr && term->opcode == Opcode::kBranch) {
        HIRLabel* target = term->src1.label;
        if (target != nullptr) {
          HIRLabel* resolved = FollowTrampoline(target, max_hops);
          if (resolved != target) {
            term->src1.label = resolved;
            module.InvalidateCfg();
            local_changed = true;
            any_changed = true;
          }
          if (term->src1.label != nullptr && term->src1.label->block == b->next) {
            term->Remove();
            module.InvalidateCfg();
            local_changed = true;
            any_changed = true;
          }
        }
      }
    }

    // 2. Refresh CFG reachability only when needed, then prune unreachable blocks.
    if (!module.IsCfgValid()) {
      cfa.Run(module, options);
    }
    bool pruned_any = false;
    for (HIRBlock* b = module.EntryBlock(); b != nullptr;) {
      HIRBlock* next = b->next;
      if (!b->reachable && b != module.EntryBlock()) {
        module.RemoveBlock(b);
        pruned_any = true;
        local_changed = true;
        any_changed = true;
      }
      b = next;
    }

    if (pruned_any) {
      cfa.Run(module, options);
    }

    // 3. Merge single-predecessor fallthrough/unconditional blocks (never merge a block that
    //    contains kLocalUnwindTarget, since kLocalUnwindDispatch is an implicit predecessor).
    auto has_local_unwind_target = [](const HIRBlock* blk) noexcept -> bool {
      for (const HIRInstr* i = blk->instr_head; i != nullptr; i = i->next) {
        if (i->opcode == Opcode::kLocalUnwindTarget) {
          return true;
        }
      }
      return false;
    };
    for (HIRBlock* a = module.EntryBlock(); a != nullptr;) {
      if (a->outgoing_edge_count == 1U && a->outgoing_edge_head != nullptr) {
        HIRBlock* b = a->outgoing_edge_head->dst;
        if (b != nullptr && b != a && b != module.EntryBlock() && b->incoming_edge_count == 1U &&
            b == a->next && !has_local_unwind_target(b)) {
          if (a->instr_tail != nullptr && a->instr_tail->opcode == Opcode::kBranch) {
            a->instr_tail->Remove();
          }
          HIRInstr* cur = b->instr_head;
          while (cur != nullptr) {
            HIRInstr* next_instr = cur->next;
            b->RemoveInstr(cur);
            a->AppendInstr(cur);
            cur = next_instr;
          }
          a->guest_pc_end = b->guest_pc_end;
          module.RemoveBlock(b);
          local_changed = true;
          any_changed = true;
          break;
        }
      }
      a = a->next;
    }
  }

  if (!module.IsCfgValid()) {
    cfa.Run(module, options);
  }
  return any_changed;
}

}  // namespace xello::cpu::hir
