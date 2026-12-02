// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/detail/a64_lowerer_fpu.h"

namespace xello::cpu::a64 {

template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitFpuInstr(const hir::HIRInstr*);

}  // namespace xello::cpu::a64
