// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/hir_pass.h"

namespace xmetal::cpu::hir {

namespace {

[[nodiscard]] bool IsDeadRemovable(const HIRInstr* instr) noexcept {
  if (instr->opcode == Opcode::kNop) {
    return true;
  }
  const auto& info = instr->Info();
  if (info.HasSideEffects()) {
    return false;
  }
  if (instr->opcode == Opcode::kLoad &&
      HasMemFlag(static_cast<MemFlags>(instr->flags), MemFlags::kVolatile)) {
    return false;
  }
  return instr->dest == nullptr || !instr->dest->HasUses();
}

}  // namespace

bool DeadCodeEliminationPass::Run(HIRModule& module, const CompilerOptions& /*options*/) {
  bool any_changed = false;
  bool iter_changed = true;

  while (iter_changed) {
    iter_changed = false;
    // Traverse blocks and instructions in reverse order so dead chains
    // collapse rapidly within each iteration.
    for (HIRBlock* b = module.LastBlock(); b != nullptr; b = b->prev) {
      for (HIRInstr* instr = b->instr_tail; instr != nullptr;) {
        HIRInstr* prev = instr->prev;
        if (IsDeadRemovable(instr)) {
          instr->Remove();
          iter_changed = true;
          any_changed = true;
        }
        instr = prev;
      }
    }
  }

  return any_changed;
}

}  // namespace xmetal::cpu::hir
