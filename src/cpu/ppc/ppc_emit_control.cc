// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_opcode.h"

#include "ppc_emit_internal.h"

#include <cstdint>
#include <unordered_set>

namespace xello::cpu::ppc::detail {

namespace {

inline constexpr std::uint64_t k_syscall_extern_base = 0x53430000ULL;
inline constexpr std::uint32_t k_rfid_trap_code = 0x52464944U;

// Decodes PowerPC 5-bit BO field for bc / bclr / bcctr.
// When `allow_ctr_decrement` is true (bc / bclr), decrements CTR if BO[2]==0 (bit 2 == 0).
// Returns nullptr when the branch is unconditional (`(bo & 0x14) == 0x14`), otherwise returns an
// i8 predicate (0 or 1) indicating whether the branch is taken.
[[nodiscard]] hir::HIRValue* EvalBranchCondition(PpcEmitContext& ctx, std::uint8_t bo,
                                                 std::uint8_t bi, bool allow_ctr_decrement) {
  auto& b = ctx.Builder();

  const bool ignore_cond = (bo & 0x10U) != 0U;
  const bool cond_true_expected = (bo & 0x08U) != 0U;
  const bool ignore_ctr = !allow_ctr_decrement || ((bo & 0x04U) != 0U);
  const bool ctr_zero_expected = (bo & 0x02U) != 0U;

  hir::HIRValue* ctr_ok = nullptr;
  if (!ignore_ctr) {
    hir::HIRValue* ctr = b.Sub(ctx.LoadCtr(), b.LoadConstantUint64(1ULL));
    ctx.StoreCtr(ctr);
    // PowerPC 2.02 MSR[SF]=0 (Xbox 360 32-bit mode): decrement full 64-bit CTR,
    // but test only low 32 bits (CTR[32:63]) against zero (H-3).
    hir::HIRValue* ctr32 = b.Truncate(ctr, hir::TypeName::kInt32);
    hir::HIRValue* zero32 = b.LoadConstantUint32(0U);
    ctr_ok = ctr_zero_expected ? b.CompareEq(ctr32, zero32) : b.CompareNe(ctr32, zero32);
  }

  hir::HIRValue* cond_ok = nullptr;
  if (!ignore_cond) {
    hir::HIRValue* cr_bit = ctx.ExtractCrBit(bi);
    cond_ok = cond_true_expected ? cr_bit : b.Xor(cr_bit, b.LoadConstantUint8(1U));
  }

  if (ctr_ok != nullptr && cond_ok != nullptr) {
    return b.And(ctr_ok, cond_ok);
  }
  if (ctr_ok != nullptr) {
    return ctr_ok;
  }
  return cond_ok;
}

[[nodiscard]] hir::BranchFlags DecodeBranchHint(std::uint8_t bo) noexcept {
  // PowerPC 2.02 static branch prediction hint bits (a = bit 1, t = bit 0) when conditional.
  if ((bo & 0x14U) == 0x14U) {
    return hir::BranchFlags::kNone;
  }
  // When only CR or only CTR is tested, bit 1 == 1 indicates explicit static prediction in bit 0.
  if ((bo & 0x14U) == 0x04U || (bo & 0x14U) == 0x10U) {
    if ((bo & 0x02U) != 0U) {
      return ((bo & 0x01U) != 0U) ? hir::BranchFlags::kLikely : hir::BranchFlags::kUnlikely;
    }
  }
  return hir::BranchFlags::kNone;
}

void EmitBctrJumpDispatch(PpcEmitContext& ctx, const DecodedInstr& instr, hir::HIRValue* target32) {
  auto& b = ctx.Builder();

  if (const PpcSwitchTable* sw = ctx.FindSwitchTable(instr.pc); sw != nullptr) {
    std::unordered_set<std::uint32_t> emitted_targets;
    emitted_targets.reserve(sw->targets.size());
    for (const std::uint32_t case_addr : sw->targets) {
      if (!emitted_targets.insert(case_addr).second) {
        continue;
      }
      if (hir::HIRLabel* case_lbl = ctx.FindBlockLabel(case_addr); case_lbl != nullptr) {
        hir::HIRValue* match = b.CompareEq(target32, b.LoadConstantUint32(case_addr));
        b.BranchTrue(match, case_lbl);
      }
    }
  }

  b.CallIndirect(target32, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
}

template <typename EmitCallFn>
void EmitLinkedCall(PpcEmitContext& ctx, std::uint32_t next_pc, EmitCallFn&& emit_call) {
  auto& b = ctx.Builder();
  hir::HIRValue* prev_host_ret_lr = ctx.LoadHostReturnLr();
  hir::HIRValue* next_pc_val = b.LoadConstantUint64(next_pc);
  ctx.StoreLr(next_pc_val);
  ctx.StoreHostReturnLr(next_pc_val);
  emit_call();
  ctx.StoreHostReturnLr(prev_host_ret_lr);
}

void EmitBlrDispatch(PpcEmitContext& ctx) {
  auto& b = ctx.Builder();
  if (!ctx.HasMtsprLr()) {
    b.Return();
    return;
  }
  // Dynamic LR check (BUG-03): if ctx->lr matches the active host x30 return address, return via
  // host RET; otherwise tail-dispatch to the dynamically written LR target (computed jump thunks,
  // C++ unwinders, longjmp, or modified __restgprlr_* frames).
  hir::HIRValue* lr_aligned = b.And(ctx.LoadLr(), b.LoadConstantUint64(~3ULL));
  hir::HIRValue* expected_aligned = b.And(ctx.LoadHostReturnLr(), b.LoadConstantUint64(~3ULL));
  hir::HIRValue* matches = b.CompareEq(lr_aligned, expected_aligned);
  hir::HIRLabel* dynamic_target = b.NewLabel("blr_dynamic");
  b.BranchFalse(matches, dynamic_target);
  b.Return();
  b.MarkLabel(dynamic_target);
  hir::HIRValue* target32 = b.Truncate(lr_aligned, hir::TypeName::kInt32);
  b.CallIndirect(target32, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
}

void EmitBranchB(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  const std::uint32_t next_pc = instr.pc + 4U;

  if (instr.lk_bit) {
    // PPC PIC idiom `bl .+4` reads PC into LR without calling a callee.
    if (instr.branch_target == next_pc) {
      ctx.StoreLr(b.LoadConstantUint64(next_pc));
      return;
    }
    EmitLinkedCall(ctx, next_pc, [&]() { b.Call(instr.branch_target, hir::CallFlags::kNone); });
    return;
  }

  if (hir::HIRLabel* target_lbl = ctx.FindBlockLabel(instr.branch_target); target_lbl != nullptr) {
    b.Branch(target_lbl);
  } else {
    b.Call(instr.branch_target, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
  }
}

void EmitBranchBc(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  const std::uint32_t next_pc = instr.pc + 4U;
  hir::HIRValue* take = EvalBranchCondition(ctx, instr.bo, instr.bi, /*allow_ctr_decrement=*/true);
  const hir::BranchFlags hint = DecodeBranchHint(instr.bo);

  if (instr.lk_bit) {
    if (take == nullptr) {
      if (instr.branch_target == next_pc) {
        ctx.StoreLr(b.LoadConstantUint64(next_pc));
        return;
      }
      EmitLinkedCall(ctx, next_pc, [&]() { b.Call(instr.branch_target, hir::CallFlags::kNone); });
      return;
    }
    hir::HIRLabel* after = b.NewLabel("bcl_after");
    b.BranchFalse(take, after);
    if (instr.branch_target == next_pc) {
      ctx.StoreLr(b.LoadConstantUint64(next_pc));
    } else {
      EmitLinkedCall(ctx, next_pc, [&]() { b.Call(instr.branch_target, hir::CallFlags::kNone); });
    }
    b.Branch(after);
    b.MarkLabel(after);
    return;
  }

  hir::HIRLabel* target_lbl = ctx.FindBlockLabel(instr.branch_target);
  if (take == nullptr) {
    if (target_lbl != nullptr) {
      b.Branch(target_lbl);
    } else {
      b.Call(instr.branch_target, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
    }
    return;
  }

  if (target_lbl != nullptr) {
    b.BranchTrue(take, target_lbl, hint);
    return;
  }

  // Conditional branch targeting an address outside the current function -> external tail call.
  hir::HIRLabel* fallthrough = b.NewLabel("bc_tail_fall");
  b.BranchFalse(take, fallthrough);
  b.Call(instr.branch_target, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
  b.MarkLabel(fallthrough);
}

void EmitBranchBclr(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  const std::uint32_t next_pc = instr.pc + 4U;

  // Capture old LR before any LK=1 overwrite.
  hir::HIRValue* old_lr = instr.lk_bit ? ctx.LoadLr() : nullptr;
  hir::HIRValue* take = EvalBranchCondition(ctx, instr.bo, instr.bi, /*allow_ctr_decrement=*/true);

  if (!instr.lk_bit) {
    if (take == nullptr) {
      EmitBlrDispatch(ctx);
      return;
    }
    hir::HIRLabel* fallthrough = b.NewLabel("bclr_fall");
    b.BranchFalse(take, fallthrough);
    EmitBlrDispatch(ctx);
    b.MarkLabel(fallthrough);
    return;
  }

  hir::HIRValue* target32 =
      b.Truncate(b.And(old_lr, b.LoadConstantUint64(~3ULL)), hir::TypeName::kInt32);
  if (take == nullptr) {
    EmitLinkedCall(ctx, next_pc, [&]() { b.CallIndirect(target32, hir::CallFlags::kNone); });
    return;
  }

  hir::HIRLabel* after = b.NewLabel("bclrl_after");
  b.BranchFalse(take, after);
  EmitLinkedCall(ctx, next_pc, [&]() { b.CallIndirect(target32, hir::CallFlags::kNone); });
  b.Branch(after);
  b.MarkLabel(after);
}

void EmitBranchBcctr(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();
  const std::uint32_t next_pc = instr.pc + 4U;

  // Per PowerPC 2.02, bcctr never decrements CTR.
  hir::HIRValue* take = EvalBranchCondition(ctx, instr.bo, instr.bi, /*allow_ctr_decrement=*/false);
  hir::HIRValue* target32 =
      b.Truncate(b.And(ctx.LoadCtr(), b.LoadConstantUint64(~3ULL)), hir::TypeName::kInt32);

  if (!instr.lk_bit) {
    if (take == nullptr) {
      EmitBctrJumpDispatch(ctx, instr, target32);
      return;
    }
    hir::HIRLabel* fallthrough = b.NewLabel("bcctr_fall");
    b.BranchFalse(take, fallthrough);
    EmitBctrJumpDispatch(ctx, instr, target32);
    b.MarkLabel(fallthrough);
    return;
  }

  if (take == nullptr) {
    EmitLinkedCall(ctx, next_pc, [&]() { b.CallIndirect(target32, hir::CallFlags::kNone); });
    return;
  }

  hir::HIRLabel* after = b.NewLabel("bcctrl_after");
  b.BranchFalse(take, after);
  EmitLinkedCall(ctx, next_pc, [&]() { b.CallIndirect(target32, hir::CallFlags::kNone); });
  b.Branch(after);
  b.MarkLabel(after);
}

void EmitTrap(PpcEmitContext& ctx, const DecodedInstr& instr, bool is_64bit, bool is_imm) {
  auto& b = ctx.Builder();
  const std::uint8_t to = instr.bo & 0x1FU;

  if (to == 0U) {
    b.Nop();
    return;
  }
  if (to == 31U) {
    b.Trap(instr.raw);
    return;
  }

  hir::HIRValue* lhs = ctx.LoadGpr(instr.ra);
  hir::HIRValue* rhs = nullptr;
  if (is_64bit) {
    rhs = is_imm ? b.LoadConstantInt64(instr.simm) : ctx.LoadGpr(instr.rb);
  } else {
    lhs = b.Truncate(lhs, hir::TypeName::kInt32);
    rhs = is_imm ? b.LoadConstantInt32(instr.simm)
                 : b.Truncate(ctx.LoadGpr(instr.rb), hir::TypeName::kInt32);
  }

  hir::HIRValue* cond = nullptr;
  const auto or_cond = [&](hir::HIRValue* pred) {
    cond = (cond == nullptr) ? pred : b.Or(cond, pred);
  };

  if ((to & 0x10U) != 0U) {
    or_cond(b.CompareSlt(lhs, rhs));
  }
  if ((to & 0x08U) != 0U) {
    or_cond(b.CompareSgt(lhs, rhs));
  }
  if ((to & 0x04U) != 0U) {
    or_cond(b.CompareEq(lhs, rhs));
  }
  if ((to & 0x02U) != 0U) {
    or_cond(b.CompareUlt(lhs, rhs));
  }
  if ((to & 0x01U) != 0U) {
    or_cond(b.CompareUgt(lhs, rhs));
  }

  hir::HIRLabel* no_trap = b.NewLabel("no_trap");
  b.BranchFalse(cond, no_trap);
  b.Trap(instr.raw);
  b.MarkLabel(no_trap);
}

}  // namespace

bool EmitControlInstruction(PpcEmitContext& ctx, const DecodedInstr& instr) {
  auto& b = ctx.Builder();

  switch (instr.opcode) {
    case PpcOpcode::kB:
      EmitBranchB(ctx, instr);
      return true;
    case PpcOpcode::kBc:
      EmitBranchBc(ctx, instr);
      return true;
    case PpcOpcode::kBclr:
      EmitBranchBclr(ctx, instr);
      return true;
    case PpcOpcode::kBcctr:
      EmitBranchBcctr(ctx, instr);
      return true;
    case PpcOpcode::kSc:
      b.CallExtern(k_syscall_extern_base | static_cast<std::uint64_t>(instr.uimm),
                   hir::CallFlags::kNone);
      return true;
    case PpcOpcode::kRfid:
      b.Trap(k_rfid_trap_code);
      return true;
    case PpcOpcode::kTwi:
      EmitTrap(ctx, instr, /*is_64bit=*/false, /*is_imm=*/true);
      return true;
    case PpcOpcode::kTdi:
      EmitTrap(ctx, instr, /*is_64bit=*/true, /*is_imm=*/true);
      return true;
    case PpcOpcode::kTw:
      EmitTrap(ctx, instr, /*is_64bit=*/false, /*is_imm=*/false);
      return true;
    case PpcOpcode::kTd:
      EmitTrap(ctx, instr, /*is_64bit=*/true, /*is_imm=*/false);
      return true;
    default:
      return false;
  }
}

}  // namespace xello::cpu::ppc::detail
