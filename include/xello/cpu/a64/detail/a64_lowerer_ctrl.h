// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_hir_lowerer.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xello::cpu::a64 {

template <typename RelocPolicy>
void A64HirInstructionLowerer<RelocPolicy>::EmitDirectTableDispatch(std::uint32_t target_addr,
                                                                    bool is_tail) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  EmitLoadImm32(cg.w16, target_addr);
  const std::uint32_t code_base = policy_.GuestCodeBase();
  const std::uint32_t code_size = policy_.GuestCodeSize();
  const bool in_indir = (code_size > 0U && (target_addr & 3U) == 0U && target_addr >= code_base &&
                         (target_addr - code_base) < code_size);
  if (in_indir) {
    const FastLabelId slow_resolve = AllocFastLabel();
    const FastLabelId done_label = is_tail ? k_invalid_fast_label : AllocFastLabel();
    const std::uint64_t slot_byte_offset =
        static_cast<std::uint64_t>(target_addr - code_base) * 2ULL;
    if (slot_byte_offset <= 32760ULL) {
      cg.ldr(cg.x17, ptr(cg.x23, static_cast<std::uint32_t>(slot_byte_offset)));
    } else {
      EmitLoadImm64(cg.x17, slot_byte_offset);
      cg.ldr(cg.x17, ptr(cg.x23, cg.x17));
    }
    EmitCbzBranch(cg.x17, slow_resolve);
    if (is_tail) {
      cg.br(cg.x17);
    } else {
      cg.blr(cg.x17);
      BindFastLabel(done_label);
    }
    DeferColdStub([this, is_tail, slow_resolve, done_label]() {
      CodeGenerator& cold_cg = Asm();
      BindFastLabel(slow_resolve);
      policy_.EmitLoadHelperAddr(*this, 17U, LowererHelperId::kResolveFunctionThunk);
      if (is_tail) {
        cold_cg.br(cold_cg.x17);
      } else {
        cold_cg.blr(cold_cg.x17);
        EmitFastB(done_label);
      }
    });
    return;
  }

  policy_.EmitLoadHelperAddr(*this, 17U, LowererHelperId::kResolveFunctionThunk);
  if (is_tail) {
    cg.br(cg.x17);
  } else {
    cg.blr(cg.x17);
  }
}

template <typename RelocPolicy>
void A64HirInstructionLowerer<RelocPolicy>::EmitIndirectTableDispatch(bool is_tail) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  const std::uint32_t code_base = policy_.GuestCodeBase();
  const std::uint32_t code_size = policy_.GuestCodeSize();
  if (code_size > 0U) {
    const FastLabelId slow_resolve = AllocFastLabel();
    const FastLabelId done_label = is_tail ? k_invalid_fast_label : AllocFastLabel();
    EmitTstImmSafe(cg.w16, 3U);
    EmitCondBranch(NE, slow_resolve);
    EmitLoadImm32(cg.w17, code_base);
    cg.sub(cg.w17, cg.w16, cg.w17);
    EmitLoadImm32(cg.w0, code_size);  // x0 was saved in live regs (or dead on tail)
    cg.cmp(cg.w17, cg.w0);
    EmitCondBranch(HS, slow_resolve);
    cg.lsr(cg.w17, cg.w17, 2U);
    cg.ldr(cg.x17, ptr(cg.x23, cg.x17, LSL, 3U));
    EmitCbzBranch(cg.x17, slow_resolve);
    if (is_tail) {
      cg.br(cg.x17);
    } else {
      cg.blr(cg.x17);
      BindFastLabel(done_label);
    }
    DeferColdStub([this, is_tail, slow_resolve, done_label]() {
      CodeGenerator& cold_cg = Asm();
      BindFastLabel(slow_resolve);
      policy_.EmitLoadHelperAddr(*this, 17U, LowererHelperId::kResolveFunctionThunk);
      if (is_tail) {
        cold_cg.br(cold_cg.x17);
      } else {
        cold_cg.blr(cold_cg.x17);
        EmitFastB(done_label);
      }
    });
    return;
  }

  policy_.EmitLoadHelperAddr(*this, 17U, LowererHelperId::kResolveFunctionThunk);
  if (is_tail) {
    cg.br(cg.x17);
  } else {
    cg.blr(cg.x17);
  }
}

template <typename RelocPolicy>
bool A64HirInstructionLowerer<RelocPolicy>::EmitCtrlInstr(const hir::HIRInstr* instr) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;

  switch (op) {
    case hir::Opcode::kBranch: {
      const hir::HIRLabel* target = instr->src1.label;
      if (target == nullptr || target->block == nullptr) {
        return false;
      }
      if (ModuleHasVmxFp() && ShouldPreSwitchBranchToVmx(instr)) {
        EnsureFpcrMode(FpcrMode::kVmx);
      }
      if (CurrentBlock() != nullptr && target->block == CurrentBlock()->next) {
        return true;
      }
      EmitFastB(FastLabelForBlock(target->block));
      return true;
    }

    case hir::Opcode::kBranchTrue:
    case hir::Opcode::kBranchFalse: {
      const hir::HIRValue* cond = instr->src1.value;
      const hir::HIRLabel* target = instr->src2.label;
      if (cond == nullptr || target == nullptr || target->block == nullptr) {
        return false;
      }
      const FastLabelId dst_label = TargetLabelForCondBranch(instr, target->block);

      // CPU-OPT-5: Single-instruction TBNZ / TBZ for fused single-use constant kExtractBit!
      if (const hir::HIRInstr* eb = FindFusedExtractBit(instr); eb != nullptr) {
        const hir::HIRValue* src = eb->src1.value;
        const auto bit = static_cast<std::uint32_t>(eb->src2.value->ConstantMaskedUint64());
        if (src->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          if (use_long_tbz_branches_) {
            if (op == hir::Opcode::kBranchTrue) {
              cg.tbz(s, bit, 8);
            } else {
              cg.tbnz(s, bit, 8);
            }
            EmitFastB(dst_label);
          } else if (op == hir::Opcode::kBranchTrue) {
            EmitFastTbnz(s, bit, dst_label);
          } else {
            EmitFastTbz(s, bit, dst_label);
          }
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          if (use_long_tbz_branches_) {
            if (op == hir::Opcode::kBranchTrue) {
              cg.tbz(s, bit, 8);
            } else {
              cg.tbnz(s, bit, 8);
            }
            EmitFastB(dst_label);
          } else if (op == hir::Opcode::kBranchTrue) {
            EmitFastTbnz(s, bit, dst_label);
          } else {
            EmitFastTbz(s, bit, dst_label);
          }
        }
        return true;
      }

      // Tier-2 Fused Compare + Branch fast path (cmp + b.<cc> or single cbz/cbnz!).
      if constexpr (RelocPolicy::supports_compare_branch_fusion) {
        if (const hir::HIRInstr* cmp = FindFusedCompare(instr); cmp != nullptr) {
          const hir::Opcode eff_cmp =
              (op == hir::Opcode::kBranchTrue) ? cmp->opcode : InvertIntCompare(cmp->opcode);

          if (!use_long_branches_ &&
              (eff_cmp == hir::Opcode::kCompareEq || eff_cmp == hir::Opcode::kCompareNe) &&
              cmp->src2.value->IsConstantZero() &&
              (cmp->src1.value->type == hir::TypeName::kInt64 ||
               cmp->src1.value->type == hir::TypeName::kInt32)) {
            if (cmp->src1.value->type == hir::TypeName::kInt64) {
              const XReg s = LoadGpr64(cmp->src1.value, cg.x16);
              if (eff_cmp == hir::Opcode::kCompareEq) {
                EmitFastCbz(s, dst_label);
              } else {
                EmitFastCbnz(s, dst_label);
              }
            } else {
              const WReg s = LoadGpr32(cmp->src1.value, cg.w16);
              if (eff_cmp == hir::Opcode::kCompareEq) {
                EmitFastCbz(s, dst_label);
              } else {
                EmitFastCbnz(s, dst_label);
              }
            }
            return true;
          }

          EmitIntCmpFlags(cmp);
          EmitCondBranch(CompareOpcodeToCond(eff_cmp), dst_label);
          return true;
        }
      }

      if (cond->type == hir::TypeName::kInt64) {
        const XReg c = LoadGpr64(cond, cg.x16);
        if (use_long_branches_) {
          if (op == hir::Opcode::kBranchTrue) {
            cg.cbz(c, 8);
          } else {
            cg.cbnz(c, 8);
          }
          EmitFastB(dst_label);
        } else if (op == hir::Opcode::kBranchTrue) {
          EmitFastCbnz(c, dst_label);
        } else {
          EmitFastCbz(c, dst_label);
        }
      } else {
        const WReg c = LoadGpr32(cond, cg.w16);
        if (use_long_branches_) {
          if (op == hir::Opcode::kBranchTrue) {
            cg.cbz(c, 8);
          } else {
            cg.cbnz(c, 8);
          }
          EmitFastB(dst_label);
        } else if (op == hir::Opcode::kBranchTrue) {
          EmitFastCbnz(c, dst_label);
        } else {
          EmitFastCbz(c, dst_label);
        }
      }
      return true;
    }

    case hir::Opcode::kCall: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const auto target_addr = static_cast<std::uint32_t>(instr->src1.offset);
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);

      policy_.OnDirectCallSite(*this, target_addr);

      if (is_tail_or_noreturn) {
        if constexpr (RelocPolicy::supports_promoted_context) {
          policy_.EmitFlushModifiedPromoted(*this);
        }
        // True tail call (CPU-OPT-3 / C-2): tear down frame without clobbering w16 or x17
        // and tail-branch via B / BR so host stack never grows!
        EmitFrameTeardownNoScratch();
        if (!policy_.TryEmitDirectCall(*this, target_addr, /*is_tail=*/true)) {
          EmitDirectTableDispatch(target_addr, /*is_tail=*/true);
        }
        return true;
      }

      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitFlushPromotedForDirectCall(*this, target_addr);
      }
      const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/false);
      EmitSaveLiveRegs(live);

      if (!policy_.TryEmitDirectCall(*this, target_addr, /*is_tail=*/false)) {
        EmitDirectTableDispatch(target_addr, /*is_tail=*/false);
      }

      EmitRestoreLiveRegs(live);
      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitReloadPromotedAfterDirectCall(*this, target_addr);
      }
      return true;
    }

    case hir::Opcode::kCallIndirect: {
      policy_.OnGuestCall();
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);

      const WReg target_w = LoadGpr32(instr->src1.value, cg.w16);
      if (target_w.getIdx() != reg_idx_scratch0) {
        cg.mov(cg.w16, target_w);
      }

      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitFlushModifiedPromoted(*this);
      }

      if (is_tail_or_noreturn) {
        EmitFrameTeardownNoScratch();
        Label unused_after;
        (void)policy_.EmitPolymorphicIndirectGuards(*this, instr->guest_pc, /*is_tail=*/true,
                                                    unused_after);
        EmitIndirectTableDispatch(/*is_tail=*/true);
        return true;
      }

      const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/false);
      EmitSaveLiveRegs(live);

      Label after_call;
      const bool emitted_guards = policy_.EmitPolymorphicIndirectGuards(
          *this, instr->guest_pc, /*is_tail=*/false, after_call);
      EmitIndirectTableDispatch(/*is_tail=*/false);
      if (emitted_guards) {
        cg.L(after_call);
      }

      EmitRestoreLiveRegs(live);
      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitLoadAllPromoted(*this);
      }
      return true;
    }

    case hir::Opcode::kCallExtern: {
      // Lower internal PPC FPSCR / VSCR sync & lazy FPSR.QC fold inline without GuestToHostThunk.
      if (instr->src1.offset == ppc::ppc_internal_sync_vscr_extern_id) {
        EmitSyncVmxFpcr();
        // [P2-PPC-09]: Clear ARM64 sticky FPSR.QC (bit 27) on mtvscr so subsequent mfvscr sees the
        // exact SAT bit written to PPCContext::vscr plus only post-mtvscr hardware saturations.
        EmitMrsFpsr(cg.x16);
        const FastLabelId qc_clear_done = AllocFastLabel();
        EmitFastTbz(cg.w16, 27U, qc_clear_done);
        EmitAndImmSafe(cg.x16, cg.x16, ~(1ULL << 27U));
        EmitMsrFpsr(cg.x16);
        BindFastLabel(qc_clear_done);
        SetCurrentFpcrMode(FpcrMode::kVmx);
        return true;
      }
      if (instr->src1.offset == ppc::ppc_internal_fold_vscr_sat_extern_id) {
        // [P2-PPC-09]: Lazily fold ARM64 sticky FPSR.QC (bit 27) into PPCContext::vscr.SAT (bit 0)
        // without touching x18 or altering host FPCR (preserving VSCR.NJ=1 / FPCR.AH=1).
        EmitMrsFpsr(cg.x16);
        cg.ubfx(cg.w16, cg.w16, 27U, 1U);
        cg.ldr(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
        cg.orr(cg.w17, cg.w17, cg.w16);
        cg.str(cg.w17, ptr(cg.x19, static_cast<std::uint32_t>(ppc::OffsetOfVscr())));
        return true;
      }
      if (instr->src1.offset == ppc::ppc_internal_sync_fpcr_extern_id) {
        EmitSyncScalarFpcr();
        SetCurrentFpcrMode(FpcrMode::kScalar);
        return true;
      }
      policy_.OnGuestCall();
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);

      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitFlushModifiedPromoted(*this);
      }

      if (is_tail_or_noreturn) {
        EmitFrameTeardownNoScratch();
        EmitLoadImm64(cg.x0, instr->src1.offset);
        policy_.EmitLoadHelperAddr(*this, 17U, LowererHelperId::kGuestToHostThunk);
        cg.br(cg.x17);
        return true;
      }

      const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/false);
      EmitSaveLiveRegs(live);
      EmitLoadImm64(cg.x0, instr->src1.offset);
      policy_.EmitLoadHelperAddr(*this, 17U, LowererHelperId::kGuestToHostThunk);
      cg.blr(cg.x17);
      EmitRestoreLiveRegs(live);
      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitLoadAllPromoted(*this);
      }
      return true;
    }

    case hir::Opcode::kReturn: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      if (CurrentBlock() != nullptr && CurrentBlock()->next == nullptr && instr->next == nullptr) {
        return true;
      }
      EmitFastB(EpilogueLabel());
      return true;
    }

    case hir::Opcode::kLocalUnwindTarget: {
      cg.L(LocalUnwindLabel(static_cast<std::uint32_t>(instr->src1.offset)));
      // [S7-CPU-01]: Force FpcrMode::kUnknown at every local unwind target so resumed code
      // unconditionally re-syncs host FPCR on its next scalar FP or VMX FP instruction.
      if (ModuleHasVmxFp()) {
        SetCurrentFpcrMode(FpcrMode::kUnknown);
      }
      return true;
    }

    case hir::Opcode::kLocalUnwindDispatch: {
      // [S7-CPU-01]: Force a fresh scalar FPCR sync on unwind dispatch (handles callees or
      // longjmp/RtlUnwind restoring ctx->fpscr / switching between VMX and scalar FPCR modes).
      SetCurrentFpcrMode(FpcrMode::kUnknown);
      EnsureFpcrMode(FpcrMode::kScalar);
      const auto& pcs = LocalUnwindPcs();
      if (pcs.empty()) {
        EmitFastB(EpilogueLabel());
        return true;
      }
      std::vector<std::uint32_t> sorted_pcs = pcs;
      std::ranges::sort(sorted_pcs);
      const auto off = static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc());
      cg.ldr(cg.w16, ptr(cg.x19, off));

      bool use_shared_reload = false;
      if constexpr (RelocPolicy::supports_promoted_context) {
        use_shared_reload = !use_long_branches_ && policy_.HasPromotedSlots();
      }
      const FastLabelId shared_reload_and_resume =
          use_shared_reload ? AllocFastLabel() : k_invalid_fast_label;

      auto emit_bsearch = [&](auto& self, std::size_t lo, std::size_t hi) -> void {
        if (lo >= hi) {
          EmitFastB(EpilogueLabel());
          return;
        }
        const std::size_t mid = lo + ((hi - lo) / 2U);
        const std::uint32_t pivot = sorted_pcs[mid];
        EmitLoadImm32(cg.w17, pivot);
        cg.cmp(cg.w16, cg.w17);
        const FastLabelId not_match = AllocFastLabel();
        EmitCondBranch(NE, not_match);
        if (use_shared_reload) {
          cg.adr(cg.x17, LocalUnwindLabel(pivot));
          EmitFastB(shared_reload_and_resume);
        } else {
          cg.str(cg.wzr, ptr(cg.x19, off));
          if constexpr (RelocPolicy::supports_promoted_context) {
            policy_.EmitLoadAllPromoted(*this);
          }
          cg.b(LocalUnwindLabel(pivot));
        }
        BindFastLabel(not_match);
        if (mid > lo && (mid + 1U) < hi) {
          const FastLabelId right_lbl = AllocFastLabel();
          EmitCondBranch(HI, right_lbl);
          self(self, lo, mid);
          BindFastLabel(right_lbl);
          self(self, mid + 1U, hi);
        } else if (mid > lo) {
          const FastLabelId miss = AllocFastLabel();
          EmitCondBranch(HI, miss);
          self(self, lo, mid);
          BindFastLabel(miss);
          EmitFastB(EpilogueLabel());
        } else if ((mid + 1U) < hi) {
          const FastLabelId miss = AllocFastLabel();
          EmitCondBranch(LO, miss);
          self(self, mid + 1U, hi);
          BindFastLabel(miss);
          EmitFastB(EpilogueLabel());
        } else {
          EmitFastB(EpilogueLabel());
        }
      };
      emit_bsearch(emit_bsearch, 0U, sorted_pcs.size());
      if (use_shared_reload) {
        BindFastLabel(shared_reload_and_resume);
        cg.str(cg.wzr, ptr(cg.x19, off));
        if constexpr (RelocPolicy::supports_promoted_context) {
          // EmitLoadAllPromoted uses x16/x19 only (never x17); RET x17 is BTI-safe!
          policy_.EmitLoadAllPromoted(*this);
        }
        cg.ret(cg.x17);
      }
      return true;
    }

    case hir::Opcode::kTrap: {
      const auto trap_code = static_cast<std::uint32_t>(instr->src1.imm_u64);
      if (policy_.UseHardwareTrapInstruction()) {
        if (ModuleHasVmxFp()) {
          EnsureFpcrMode(FpcrMode::kScalar);
        }
        if constexpr (RelocPolicy::supports_promoted_context) {
          policy_.EmitFlushModifiedPromoted(*this);
        }
        cg.brk(trap_code & 0xFFFFU);
      } else {
        policy_.OnGuestCall();
        const FastLabelId cold_trap = AllocFastLabel();
        EmitFastB(cold_trap);
        const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/false);
        DeferColdStub([this, cold_trap, live, trap_code]() {
          CodeGenerator& cold_cg = Asm();
          BindFastLabel(cold_trap);
          if (ModuleHasVmxFp()) {
            EnsureFpcrMode(FpcrMode::kScalar);
          }
          if constexpr (RelocPolicy::supports_promoted_context) {
            policy_.EmitFlushModifiedPromoted(*this);
          }
          EmitPushLiveRegs(live);
          policy_.EmitLoadHelperAddr(*this, 0U, LowererHelperId::kBackendPtr);
          cold_cg.mov(cold_cg.x1, cold_cg.x19);
          EmitLoadImm32(cold_cg.w2, trap_code);
          policy_.EmitLoadHelperAddr(*this, 16U, LowererHelperId::kTrapDispatchFn);
          cold_cg.blr(cold_cg.x16);
          EmitPopLiveRegs(live);
          if constexpr (RelocPolicy::supports_promoted_context) {
            policy_.EmitLoadAllPromoted(*this);
          }
          EmitFastB(EpilogueLabel());
        });
      }
      return true;
    }

    case hir::Opcode::kDebugBreak: {
      if (policy_.UseHardwareTrapInstruction()) {
        if (ModuleHasVmxFp()) {
          EnsureFpcrMode(FpcrMode::kScalar);
        }
        if constexpr (RelocPolicy::supports_promoted_context) {
          policy_.EmitFlushModifiedPromoted(*this);
        }
        cg.brk(0xF000U);
      } else {
        policy_.OnGuestCall();
        const FastLabelId cold_dbg = AllocFastLabel();
        const FastLabelId done_dbg = AllocFastLabel();
        EmitFastB(cold_dbg);
        BindFastLabel(done_dbg);
        if (ModuleHasVmxFp()) {
          SetCurrentFpcrMode(FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/false);
        DeferColdStub([this, cold_dbg, done_dbg, live]() {
          CodeGenerator& cold_cg = Asm();
          BindFastLabel(cold_dbg);
          if (ModuleHasVmxFp()) {
            EnsureFpcrMode(FpcrMode::kScalar);
          }
          if constexpr (RelocPolicy::supports_promoted_context) {
            policy_.EmitFlushModifiedPromoted(*this);
          }
          EmitPushLiveRegs(live);
          policy_.EmitLoadHelperAddr(*this, 0U, LowererHelperId::kBackendPtr);
          cold_cg.mov(cold_cg.x1, cold_cg.x19);
          EmitLoadImm32(cold_cg.w2, 0xF000U);
          policy_.EmitLoadHelperAddr(*this, 16U, LowererHelperId::kTrapDispatchFn);
          cold_cg.blr(cold_cg.x16);
          EmitPopLiveRegs(live);
          if constexpr (RelocPolicy::supports_promoted_context) {
            policy_.EmitLoadAllPromoted(*this);
          }
          EmitFastB(done_dbg);
        });
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
