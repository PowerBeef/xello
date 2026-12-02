// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_emitter.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xello::cpu::a64 {

namespace {

using namespace Xbyak_aarch64;

}  // namespace

bool A64Emitter::EmitCtrlInstr(const hir::HIRInstr* instr) {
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
      // Elide redundant branch when falling directly into the next sequential block.
      if (CurrentBlock() != nullptr && target->block == CurrentBlock()->next) {
        return true;
      }
      cg.b(LabelForBlock(target->block));
      return true;
    }

    case hir::Opcode::kBranchTrue:
    case hir::Opcode::kBranchFalse: {
      const hir::HIRValue* cond = instr->src1.value;
      const hir::HIRLabel* target = instr->src2.label;
      if (cond == nullptr || target == nullptr || target->block == nullptr) {
        return false;
      }
      Label& dst_label = TargetLabelForCondBranch(instr, target->block);

      // CPU-OPT-5: Single-instruction TBNZ / TBZ when consuming a single-use constant kExtractBit!
      if (const hir::HIRInstr* eb = FindFusedExtractBit(instr); eb != nullptr) {
        const hir::HIRValue* src = eb->src1.value;
        const auto bit = static_cast<std::uint32_t>(eb->src2.value->ConstantMaskedUint64());
        if (src->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(src, cg.x16);
          if (use_long_tbz_branches_) {
            Label skip;
            if (op == hir::Opcode::kBranchTrue) {
              cg.tbz(s, bit, skip);
            } else {
              cg.tbnz(s, bit, skip);
            }
            cg.b(dst_label);
            cg.L(skip);
          } else if (op == hir::Opcode::kBranchTrue) {
            cg.tbnz(s, bit, dst_label);
          } else {
            cg.tbz(s, bit, dst_label);
          }
        } else {
          const WReg s = LoadGpr32(src, cg.w16);
          if (use_long_tbz_branches_) {
            Label skip;
            if (op == hir::Opcode::kBranchTrue) {
              cg.tbz(s, bit, skip);
            } else {
              cg.tbnz(s, bit, skip);
            }
            cg.b(dst_label);
            cg.L(skip);
          } else if (op == hir::Opcode::kBranchTrue) {
            cg.tbnz(s, bit, dst_label);
          } else {
            cg.tbz(s, bit, dst_label);
          }
        }
        return true;
      }

      if (cond->type == hir::TypeName::kInt64) {
        const XReg c = LoadGpr64(cond, cg.x16);
        if (use_long_branches_) {
          Label skip;
          if (op == hir::Opcode::kBranchTrue) {
            cg.cbz(c, skip);
          } else {
            cg.cbnz(c, skip);
          }
          cg.b(dst_label);
          cg.L(skip);
        } else if (op == hir::Opcode::kBranchTrue) {
          cg.cbnz(c, dst_label);
        } else {
          cg.cbz(c, dst_label);
        }
      } else {
        const WReg c = LoadGpr32(cond, cg.w16);
        if (use_long_branches_) {
          Label skip;
          if (op == hir::Opcode::kBranchTrue) {
            cg.cbz(c, skip);
          } else {
            cg.cbnz(c, skip);
          }
          cg.b(dst_label);
          cg.L(skip);
        } else if (op == hir::Opcode::kBranchTrue) {
          cg.cbnz(c, dst_label);
        } else {
          cg.cbz(c, dst_label);
        }
      }
      return true;
    }

    case hir::Opcode::kCall:
    case hir::Opcode::kCallIndirect: {
      // Calling convention invariant (BUG-05): restore scalar FPCR before any guest call/tail-call
      // and BEFORE loading w16 (EmitSyncScalarFpcr uses x16/x17).
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);
      const LiveSaveState live =
          is_tail_or_noreturn ? LiveSaveState{} : ComputeLiveAcross(instr, /*is_cpp_helper=*/false);

      // Load 32-bit guest target address into w16 (ResolveFunctionThunk input convention!).
      if (op == hir::Opcode::kCall) {
        const auto target_addr = static_cast<std::uint32_t>(instr->src1.offset);
        if (!is_tail_or_noreturn) {
          EmitSaveLiveRegs(live);
        }
        EmitLoadImm32(cg.w16, target_addr);

        // CPU-OPT-3 + CPU-OPT-6: Streamlined Tier-1 direct kCall fast path with cold
        // ResolveFunctionThunk load split after EmitEpilogue() so warm calls stay contiguous!
        const bool in_indir_table =
            (env_.code_cache != nullptr && env_.code_cache->guest_code_size() > 0U &&
             (target_addr & 3U) == 0U && target_addr >= env_.code_cache->guest_code_base() &&
             (target_addr - env_.code_cache->guest_code_base()) <
                 env_.code_cache->guest_code_size());
        if (in_indir_table) {
          Label& cold_resolve = NewColdLabel();
          Label& call_target = NewColdLabel();
          const std::uint64_t slot_byte_offset =
              static_cast<std::uint64_t>(target_addr - env_.code_cache->guest_code_base()) * 2ULL;
          if (slot_byte_offset <= 32760ULL) {
            cg.ldr(cg.x17, ptr(cg.x23, static_cast<std::uint32_t>(slot_byte_offset)));
          } else {
            EmitLoadImm64(cg.x17, slot_byte_offset);
            cg.ldr(cg.x17, ptr(cg.x23, cg.x17));
          }
          if (!use_long_branches_) {
            cg.cbz(cg.x17, cold_resolve);
          } else {
            Label hit;
            cg.cbnz(cg.x17, hit);
            cg.b(cold_resolve);
            cg.L(hit);
          }
          cg.L(call_target);
          DeferColdStub([this, &cold_resolve, &call_target]() {
            CodeGenerator& cold_cg = Asm();
            cold_cg.L(cold_resolve);
            EmitLoadImm64(cold_cg.x17,
                          reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk));
            cold_cg.b(call_target);
          });
        } else {
          EmitLoadImm64(cg.x17, reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk));
        }

        if (is_tail_or_noreturn) {
          // True tail call (CPU-OPT-3 / C-2): tear down frame without clobbering w16 or x17
          // and tail-branch via BR so host stack never grows!
          EmitFrameTeardownNoScratch();
          cg.br(cg.x17);
        } else {
          cg.blr(cg.x17);
          EmitRestoreLiveRegs(live);
        }
        return true;
      }

      const WReg target_w = LoadGpr32(instr->src1.value, cg.w16);
      if (target_w.getIdx() != reg_idx_scratch0) {
        cg.mov(cg.w16, target_w);
      }

      if (!is_tail_or_noreturn) {
        EmitSaveLiveRegs(live);
      }

      // Fast indirection-table dispatch via pinned x23 with slow_resolve placed after
      // EmitEpilogue() (CPU-OPT-6):
      if (env_.code_cache != nullptr && env_.code_cache->guest_code_size() > 0U) {
        Label& slow_resolve = NewColdLabel();
        Label& call_target = NewColdLabel();
        const std::uint32_t code_base = env_.code_cache->guest_code_base();
        const std::uint32_t code_size = env_.code_cache->guest_code_size();

        // Check alignment (guest_addr & 3) == 0
        cg.tst(cg.w16, 3U);
        EmitCondBranch(NE, slow_resolve);

        // Compute offset = guest_addr - code_base in w17
        EmitLoadImm32(cg.w17, code_base);
        cg.sub(cg.w17, cg.w16, cg.w17);

        // Bounds check offset < code_size (unsigned compare)
        EmitLoadImm32(cg.w0, code_size);  // x0 was saved in live regs above (or dead on tail)
        cg.cmp(cg.w17, cg.w0);
        EmitCondBranch(HS, slow_resolve);

        // Slot index = offset >> 2; byte offset = slot << 3 = (offset >> 2) << 3.
        cg.lsr(cg.w17, cg.w17, 2U);
        cg.ldr(cg.x17, ptr(cg.x23, cg.x17, LSL, 3U));
        if (!use_long_branches_) {
          cg.cbz(cg.x17, slow_resolve);
        } else {
          Label hit;
          cg.cbnz(cg.x17, hit);
          cg.b(slow_resolve);
          cg.L(hit);
        }
        cg.L(call_target);
        DeferColdStub([this, &slow_resolve, &call_target]() {
          CodeGenerator& cold_cg = Asm();
          cold_cg.L(slow_resolve);
          EmitLoadImm64(cold_cg.x17, reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk));
          cold_cg.b(call_target);
        });
      } else {
        EmitLoadImm64(cg.x17, reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk));
      }

      if (is_tail_or_noreturn) {
        // True tail call (CPU-OPT-3 / C-2): tear down frame without clobbering w16
        // (ResolveFunctionThunk guest_addr) or x17 (host target) and tail-branch via BR!
        EmitFrameTeardownNoScratch();
        cg.br(cg.x17);
      } else {
        cg.blr(cg.x17);
        EmitRestoreLiveRegs(live);
      }
      return true;
    }

    case hir::Opcode::kCallExtern: {
      // Lower internal PPC FPSCR / VSCR sync calls inline without GuestToHostThunk (BUG-05).
      if (instr->src1.offset == ppc::ppc_internal_sync_vscr_extern_id) {
        EmitSyncVmxFpcr();
        SetCurrentFpcrMode(FpcrMode::kVmx);
        return true;
      }
      if (instr->src1.offset == ppc::ppc_internal_sync_fpcr_extern_id) {
        EmitSyncScalarFpcr();
        SetCurrentFpcrMode(FpcrMode::kScalar);
        return true;
      }
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);
      const LiveSaveState live = is_tail_or_noreturn ? LiveSaveState{} : ComputeLiveAcross(instr);
      if (!is_tail_or_noreturn) {
        EmitSaveLiveRegs(live);
      }
      EmitLoadImm64(cg.x0, instr->src1.offset);
      EmitLoadImm64(cg.x17, reinterpret_cast<std::uintptr_t>(env_.guest_to_host_thunk));
      if (is_tail_or_noreturn) {
        EmitFrameTeardownNoScratch();
        cg.br(cg.x17);
      } else {
        cg.blr(cg.x17);
        EmitRestoreLiveRegs(live);
      }
      return true;
    }

    case hir::Opcode::kReturn: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      // Jump to canonical function epilogue (or fall through if last instruction of last block).
      if (CurrentBlock() != nullptr && CurrentBlock()->next == nullptr && instr->next == nullptr) {
        return true;
      }
      cg.b(EpilogueLabel());
      return true;
    }

    case hir::Opcode::kLocalUnwindTarget: {
      // Zero-instruction ARM64 label marker bound right after a local `bl` site's unwind check.
      cg.L(LocalUnwindLabel(static_cast<std::uint32_t>(instr->src1.offset)));
      return true;
    }

    case hir::Opcode::kLocalUnwindDispatch: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const auto& pcs = LocalUnwindPcs();
      if (pcs.empty()) {
        cg.b(EpilogueLabel());
        return true;
      }
      // Sort once into a local view for O(log K) binary search over all local post-`bl` return
      // PCs in this function (ZERO HIR CFG back-edges!). Every target jump is an unconditional
      // 26-bit `B` (±128 MiB range); unmatched targets fall through to EpilogueLabel() (`RET`),
      // preserving `dynamic_blr_target_pc` for ancestor frames or `HostToGuestThunk` ([S6-CPU-02]).
      std::vector<std::uint32_t> sorted_pcs = pcs;
      std::ranges::sort(sorted_pcs);
      const auto off = static_cast<std::uint32_t>(ppc::OffsetOfDynamicBlrTargetPc());
      cg.ldr(cg.w16, ptr(cg.x19, off));
      auto emit_bsearch = [&](auto& self, std::size_t lo, std::size_t hi) -> void {
        if (lo >= hi) {
          cg.b(EpilogueLabel());
          return;
        }
        const std::size_t mid = lo + ((hi - lo) / 2U);
        const std::uint32_t pivot = sorted_pcs[mid];
        EmitLoadImm32(cg.w17, pivot);
        cg.cmp(cg.w16, cg.w17);
        Label not_match;
        cg.b(NE, not_match);
        cg.str(cg.wzr, ptr(cg.x19, off));
        cg.b(LocalUnwindLabel(pivot));
        cg.L(not_match);
        if (mid > lo && (mid + 1U) < hi) {
          Label right_lbl;
          EmitCondBranch(HI, right_lbl);
          self(self, lo, mid);
          cg.L(right_lbl);
          self(self, mid + 1U, hi);
        } else if (mid > lo) {
          Label miss;
          EmitCondBranch(HI, miss);
          self(self, lo, mid);
          cg.L(miss);
          cg.b(EpilogueLabel());
        } else if ((mid + 1U) < hi) {
          Label miss;
          EmitCondBranch(LO, miss);
          self(self, mid + 1U, hi);
          cg.L(miss);
          cg.b(EpilogueLabel());
        } else {
          cg.b(EpilogueLabel());
        }
      };
      emit_bsearch(emit_bsearch, 0U, sorted_pcs.size());
      return true;
    }

    case hir::Opcode::kTrap: {
      const auto trap_code = static_cast<std::uint32_t>(instr->src1.imm_u64);
      if (env_.use_hardware_trap_instruction || env_.trap_dispatch_fn == nullptr) {
        if (ModuleHasVmxFp()) {
          EnsureFpcrMode(FpcrMode::kScalar);
        }
        cg.brk(trap_code & 0xFFFFU);
      } else {
        Label& cold_trap = NewColdLabel();
        cg.b(cold_trap);
        const LiveSaveState live = ComputeLiveAcross(instr);
        DeferColdStub([this, &cold_trap, live, trap_code]() {
          CodeGenerator& cold_cg = Asm();
          cold_cg.L(cold_trap);
          if (ModuleHasVmxFp()) {
            EnsureFpcrMode(FpcrMode::kScalar);
          }
          EmitPushLiveRegs(live);
          EmitLoadImm64(cold_cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
          cold_cg.mov(cold_cg.x1, cold_cg.x19);
          EmitLoadImm32(cold_cg.w2, trap_code);
          EmitLoadImm64(cold_cg.x16, reinterpret_cast<std::uintptr_t>(env_.trap_dispatch_fn));
          cold_cg.blr(cold_cg.x16);
          EmitPopLiveRegs(live);
          cold_cg.b(EpilogueLabel());
        });
      }
      return true;
    }

    case hir::Opcode::kDebugBreak: {
      if (env_.use_hardware_trap_instruction || env_.trap_dispatch_fn == nullptr) {
        if (ModuleHasVmxFp()) {
          EnsureFpcrMode(FpcrMode::kScalar);
        }
        cg.brk(0xF000U);
      } else {
        Label& cold_dbg = NewColdLabel();
        Label& done_dbg = NewColdLabel();
        cg.b(cold_dbg);
        cg.L(done_dbg);
        if (ModuleHasVmxFp()) {
          SetCurrentFpcrMode(FpcrMode::kScalar);
        }
        const LiveSaveState live = ComputeLiveAcross(instr);
        DeferColdStub([this, &cold_dbg, &done_dbg, live]() {
          CodeGenerator& cold_cg = Asm();
          cold_cg.L(cold_dbg);
          if (ModuleHasVmxFp()) {
            EnsureFpcrMode(FpcrMode::kScalar);
          }
          EmitPushLiveRegs(live);
          EmitLoadImm64(cold_cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
          cold_cg.mov(cold_cg.x1, cold_cg.x19);
          EmitLoadImm32(cold_cg.w2, 0xF000U);
          EmitLoadImm64(cold_cg.x16, reinterpret_cast<std::uintptr_t>(env_.trap_dispatch_fn));
          cold_cg.blr(cold_cg.x16);
          EmitPopLiveRegs(live);
          cold_cg.b(done_dbg);
        });
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
