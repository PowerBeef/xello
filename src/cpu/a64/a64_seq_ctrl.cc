// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/detail/a64_lowerer_ctrl.h"

namespace xello::cpu::a64 {

template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitDirectTableDispatch(std::uint32_t,
                                                                                  bool);
template void A64HirInstructionLowerer<Tier1RelocPolicy>::EmitIndirectTableDispatch(bool);
template bool A64HirInstructionLowerer<Tier1RelocPolicy>::EmitCtrlInstr(const hir::HIRInstr*);

}  // namespace xello::cpu::a64
