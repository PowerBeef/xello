// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/a64/a64_emitter.h"

#include <cstdint>

namespace xmetal::cpu::a64 {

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
      Label& dst_label = LabelForBlock(target->block);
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
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);
      const LiveSaveState live = is_tail_or_noreturn ? LiveSaveState{} : ComputeLiveAcross(instr);

      // Load 32-bit guest target address into w16 (ResolveFunctionThunk input convention!).
      if (op == hir::Opcode::kCall) {
        EmitLoadImm32(cg.w16, static_cast<std::uint32_t>(instr->src1.offset));
      } else {
        const WReg target_w = LoadGpr32(instr->src1.value, cg.w16);
        if (target_w.getIdx() != reg_idx_scratch0) {
          cg.mov(cg.w16, target_w);
        }
      }

      if (!is_tail_or_noreturn) {
        EmitSaveLiveRegs(live);
      }

      // Fast indirection-table dispatch via pinned x23:
      //   if (guest_addr in [base, base + size) && (guest_addr & 3) == 0):
      //     host_ptr = x23[(guest_addr - base) >> 2]
      //     if (host_ptr != nullptr) blr host_ptr
      //   fallback -> blr ResolveFunctionThunk (w16 = guest_addr)
      Label slow_resolve;
      Label call_target;

      if (env_.code_cache != nullptr && env_.code_cache->guest_code_size() > 0U) {
        const std::uint32_t code_base = env_.code_cache->guest_code_base();
        const std::uint32_t code_size = env_.code_cache->guest_code_size();

        // Check alignment (guest_addr & 3) == 0
        cg.tst(cg.w16, 3U);
        cg.b(NE, slow_resolve);

        // Compute offset = guest_addr - code_base in w17
        EmitLoadImm32(cg.w17, code_base);
        cg.sub(cg.w17, cg.w16, cg.w17);

        // Bounds check offset < code_size (unsigned compare)
        EmitLoadImm32(cg.w0, code_size);  // x0 was saved in live regs above (or dead on tail)
        cg.cmp(cg.w17, cg.w0);
        cg.b(HS, slow_resolve);

        // Slot index = offset >> 2; byte offset = slot << 3 = (offset >> 2) << 3.
        cg.lsr(cg.w17, cg.w17, 2U);
        cg.ldr(cg.x17, ptr(cg.x23, cg.x17, LSL, 3U));
        cg.cbnz(cg.x17, call_target);
      }

      cg.L(slow_resolve);
      EmitLoadImm64(cg.x17, reinterpret_cast<std::uintptr_t>(env_.resolve_function_thunk));

      cg.L(call_target);
      cg.blr(cg.x17);

      if (is_tail_or_noreturn) {
        if (CurrentBlock() == nullptr || CurrentBlock()->next != nullptr ||
            instr->next != nullptr) {
          cg.b(EpilogueLabel());
        }
      } else {
        EmitRestoreLiveRegs(live);
      }
      return true;
    }

    case hir::Opcode::kCallExtern: {
      const bool is_tail_or_noreturn =
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kTail) ||
          hir::HasCallFlag(static_cast<hir::CallFlags>(instr->flags), hir::CallFlags::kNoReturn);
      const LiveSaveState live = is_tail_or_noreturn ? LiveSaveState{} : ComputeLiveAcross(instr);
      if (!is_tail_or_noreturn) {
        EmitSaveLiveRegs(live);
      }
      EmitLoadImm64(cg.x0, instr->src1.offset);
      EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(env_.guest_to_host_thunk));
      cg.blr(cg.x16);
      if (is_tail_or_noreturn) {
        if (CurrentBlock() == nullptr || CurrentBlock()->next != nullptr ||
            instr->next != nullptr) {
          cg.b(EpilogueLabel());
        }
      } else {
        EmitRestoreLiveRegs(live);
      }
      return true;
    }

    case hir::Opcode::kReturn: {
      // Jump to canonical function epilogue (or fall through if last instruction of last block).
      if (CurrentBlock() != nullptr && CurrentBlock()->next == nullptr && instr->next == nullptr) {
        return true;
      }
      cg.b(EpilogueLabel());
      return true;
    }

    case hir::Opcode::kTrap: {
      const auto trap_code = static_cast<std::uint32_t>(instr->src1.imm_u64);
      if (env_.use_hardware_trap_instruction || env_.trap_dispatch_fn == nullptr) {
        cg.brk(trap_code & 0xFFFFU);
      } else {
        const LiveSaveState live = ComputeLiveAcross(instr);
        EmitSaveLiveRegs(live);
        EmitLoadImm64(cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
        cg.mov(cg.x1, cg.x19);
        EmitLoadImm32(cg.w2, trap_code);
        EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(env_.trap_dispatch_fn));
        cg.blr(cg.x16);
        EmitRestoreLiveRegs(live);
        cg.b(EpilogueLabel());
      }
      return true;
    }

    case hir::Opcode::kDebugBreak: {
      if (env_.use_hardware_trap_instruction || env_.trap_dispatch_fn == nullptr) {
        cg.brk(0xF000U);
      } else {
        const LiveSaveState live = ComputeLiveAcross(instr);
        EmitSaveLiveRegs(live);
        EmitLoadImm64(cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
        cg.mov(cg.x1, cg.x19);
        EmitLoadImm32(cg.w2, 0xF000U);
        EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(env_.trap_dispatch_fn));
        cg.blr(cg.x16);
        EmitRestoreLiveRegs(live);
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xmetal::cpu::a64
