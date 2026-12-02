// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/detail/a64_lowerer_alu.h"

namespace xello::cpu::a64 {

template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitIntCmpFlags(const hir::HIRInstr*);
template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitAluInstr(const hir::HIRInstr*);

}  // namespace xello::cpu::a64
