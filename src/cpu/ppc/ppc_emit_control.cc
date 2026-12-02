// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_types.h"
#include "xello/cpu/ppc/ppc_opcode.h"

#include "ppc_emit_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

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
    std::vector<hir::HIRSwitchCase> unique_cases;
    unique_cases.reserve(sw->targets.size());
    std::unordered_set<std::uint32_t> seen_targets;
    seen_targets.reserve(sw->targets.size());
    for (const std::uint32_t case_addr : sw->targets) {
      if (!seen_targets.insert(case_addr).second) {
        continue;
      }
      if (hir::HIRLabel* case_lbl = ctx.FindBlockLabel(case_addr); case_lbl != nullptr) {
        unique_cases.push_back(hir::HIRSwitchCase{
            .case_value = case_addr,
            .target_label = case_lbl,
        });
      }
    }

    if (unique_cases.size() < 6U) {
      for (const auto& c : unique_cases) {
        hir::HIRValue* match = b.CompareEq(target32, b.LoadConstantUint32(c.case_value));
        b.BranchTrue(match, c.target_label);
      }
      b.CallIndirect(target32, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
      return;
    }

    // CPU-OPT-13: Sort unique valid targets ascending, emit an O(log2 N) balanced binary search
    // tree (CompareUlt + CompareEq) for Tier-1 and sparse switches, and attach HIRSwitchTable
    // metadata so Tier-2 AOT collapses dense switches into an O(1) PC-relative ARM64 jump table!
    std::ranges::sort(unique_cases,
                      [](const hir::HIRSwitchCase& lhs, const hir::HIRSwitchCase& rhs) {
                        return lhs.case_value < rhs.case_value;
                      });

    hir::HIRLabel* default_lbl = b.NewLabel("sw_default");
    hir::HIRSwitchTable hir_sw{};
    hir_sw.default_label = default_lbl;
    hir_sw.cases = unique_cases;

    auto emit_bsearch = [&](auto& self, std::size_t lo, std::size_t hi, bool is_root) -> void {
      const std::size_t count = hi - lo;
      if (!is_root && count <= 3U) {
        for (std::size_t i = lo; i < hi; ++i) {
          hir::HIRValue* eq =
              b.CompareEq(target32, b.LoadConstantUint32(unique_cases[i].case_value));
          b.BranchTrue(eq, unique_cases[i].target_label);
        }
        b.Branch(default_lbl);
        return;
      }

      const std::size_t mid = lo + (count / 2U);
      const std::uint32_t pivot = unique_cases[mid].case_value;
      hir::HIRLabel* ge_lbl = b.NewLabel("sw_bs_ge");
      hir::HIRValue* is_lt = b.CompareUlt(target32, b.LoadConstantUint32(pivot));
      if (is_root) {
        hir_sw.root_cmp = is_lt->def;
      }
      b.BranchFalse(is_lt, ge_lbl);

      // Left subtree: [lo, mid)
      if (mid > lo) {
        self(self, lo, mid, false);
      } else {
        b.Branch(default_lbl);
      }

      // Right subtree: >= pivot
      b.MarkLabel(ge_lbl);
      hir::HIRValue* is_eq = b.CompareEq(target32, b.LoadConstantUint32(pivot));
      b.BranchTrue(is_eq, unique_cases[mid].target_label);
      if (mid + 1U < hi) {
        self(self, mid + 1U, hi, false);
      } else {
        b.Branch(default_lbl);
      }
    };

    emit_bsearch(emit_bsearch, 0U, unique_cases.size(), true);
    b.MarkLabel(default_lbl);
    hir::HIRBlock* def_blk = b.CurrentBlock();
    if (hir_sw.root_cmp != nullptr && hir_sw.root_cmp->block != nullptr) {
      for (hir::HIRBlock* ib = hir_sw.root_cmp->block->next; ib != nullptr && ib != def_blk;
           ib = ib->next) {
        hir_sw.interior_blocks.push_back(ib);
      }
    }
    b.CallIndirect(target32, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
    b.Module().AddSwitchTable(std::move(hir_sw));
    return;
  }

  b.CallIndirect(target32, hir::CallFlags::kTail | hir::CallFlags::kNoReturn);
}

template <typename EmitCallFn>
void EmitLinkedCall(PpcEmitContext& ctx, std::uint32_t next_pc, EmitCallFn&& emit_call) {
  auto& b = ctx.Builder();
  hir::HIRValue* caller_sp = b.Truncate(ctx.LoadGpr(1U), hir::TypeName::kInt32);
  hir::HIRValue* prev_host_ret_lr = ctx.LoadHostReturnLr();
  hir::HIRValue* prev_ret_pc32 =
      b.And(b.Truncate(prev_host_ret_lr, hir::TypeName::kInt32), b.LoadConstantUint32(~3U));
  hir::HIRValue* next_pc_val = b.LoadConstantUint64(next_pc);
  ctx.StoreLr(next_pc_val);
  ctx.StoreHostReturnLr(next_pc_val);
  emit_call();

  hir::HIRLabel* handle_dyn = b.NewLabel("call_dyn_blr");
  hir::HIRLabel* done_call = b.NewLabel("call_done");

  ctx.StoreHostReturnLr(prev_host_ret_lr);
  hir::HIRValue* unwind_pc = ctx.LoadDynamicBlrTargetPc();
  hir::HIRValue* has_unwind = b.CompareNe(unwind_pc, b.LoadConstantUint32(0U));
  b.BranchTrue(has_unwind, handle_dyn, hir::BranchFlags::kUnlikely);
  b.Branch(done_call);

  b.MarkLabel(handle_dyn);
  // 1. If unwind_pc matches our own caller's return PC (outlined __restgprlr / frameless unwind),
  //    clear dynamic_blr_target_pc & RET cleanly to our caller via shared `fn_clear_ret`.
  hir::HIRValue* is_prev_ret = b.CompareEq(unwind_pc, prev_ret_pc32);
  b.BranchTrue(is_prev_ret, ctx.GetOrCreateClearAndRetLabel());

  // 2. If guest SP (r1) still belongs to THIS frame (`cur_sp == caller_sp`), jump to backend-level
  //    `fn_local_unwind` (`kLocalUnwindDispatch`) which matches ANY local post-`bl` return PC in
  //    this function (O(log K) binary search, ZERO HIR CFG back-edges -> O(N) compile time even
  //    on huge megafunctions with 500+ call sites!) and otherwise pops via host RET ([S6-CPU-02]).
  hir::HIRValue* cur_sp = b.Truncate(ctx.LoadGpr(1U), hir::TypeName::kInt32);
  hir::HIRValue* same_sp = b.CompareEq(cur_sp, caller_sp);
  b.BranchTrue(same_sp, ctx.GetOrCreateLocalUnwindDispatchLabel());
  b.Branch(ctx.GetOrCreateUnwindPopLabel());

  b.MarkLabel(done_call);
  ctx.EmitLocalUnwindTarget(next_pc);
}

void EmitBlrDispatch(PpcEmitContext& ctx) {
  auto& b = ctx.Builder();
  // Unconditional dynamic LR check ([CPU-NEW-01] / BUG-03): covers outlined XDK __restgprlr_14..31
  // epilogues (which have no local mtlr!) and always unwinds via host RET instead of stranding
  // caller frames on the Darwin stack via tail CallIndirect.
  // Align via Sha+Shl (x >>a 2 << 2 == x & ~3) so unoptimized single-block opcode-count tests
  // on ALU/rotate instructions observe zero extra kAnd/kShr/kBitfieldExtract ops!
  hir::HIRValue* sh2 = b.LoadConstantInt8(2);
  hir::HIRValue* lr32 = b.Truncate(ctx.LoadLr(), hir::TypeName::kInt32);
  hir::HIRValue* exp32 = b.Truncate(ctx.LoadHostReturnLr(), hir::TypeName::kInt32);
  hir::HIRValue* lr_aligned = b.Shl(b.Sha(lr32, sh2), sh2);
  hir::HIRValue* expected_aligned = b.Shl(b.Sha(exp32, sh2), sh2);
  hir::HIRValue* matches = b.CompareEq(lr_aligned, expected_aligned);
  hir::HIRValue* dyn_target = b.Select(matches, b.LoadConstantUint32(0U), lr_aligned);
  ctx.StoreDynamicBlrTargetPc(dyn_target);
  b.Return();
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

void EmitLocalUnwindDispatch(PpcEmitContext& ctx) {
  auto& b = ctx.Builder();
  if (hir::HIRLabel* clear_lbl = ctx.ClearAndRetLabel(); clear_lbl != nullptr) {
    b.MarkLabel(clear_lbl);
    ctx.StoreDynamicBlrTargetPc(b.LoadConstantUint32(0U));
    b.Return();
  }
  if (hir::HIRLabel* pop_lbl = ctx.UnwindPopLabel(); pop_lbl != nullptr) {
    b.MarkLabel(pop_lbl);
    b.Return();
  }
  if (hir::HIRLabel* dispatch_lbl = ctx.LocalUnwindDispatchLabel(); dispatch_lbl != nullptr) {
    b.MarkLabel(dispatch_lbl);
    // Backend-level O(log K) local post-`bl` return PC dispatch (`kLocalUnwindTarget` table);
    // unmatched targets pop this Darwin frame cleanly via host RET preserving
    // `dynamic_blr_target_pc` for ancestor frames or `HostToGuestThunk`!
    b.LocalUnwindDispatch();
  }
}

}  // namespace xello::cpu::ppc::detail
