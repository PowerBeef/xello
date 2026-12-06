// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/clock.h"
#include "xello/cpu/a64/a64_hir_lowerer.h"

#include <cstdint>

namespace xello::cpu::a64 {

template <typename RelocPolicy>
void A64HirInstructionLowerer<RelocPolicy>::EmitBeginLseInFlight(
    const Xbyak_aarch64::XReg& scratch_ptr) {
  using namespace Xbyak_aarch64;
  if (!policy_.HasReservationTable()) {
    return;
  }
  CodeGenerator& cg = Asm();
  // [CPU-NEW-03]: Increment ReservationGranule::lse_in_flight (+4) via LDADDAL +1 BEFORE the
  // inline FEAT_LSE RMW so concurrent Acquire32/64 & cross-offset CommitAndStore32/64 drain active
  // LSE writers under granule.Lock(). Preserves x17 (translated guest offset).
  if constexpr (RelocPolicy::needs_null_reservation_guard) {
    Label skip;
    policy_.EmitLoadHelperAddr(*this, static_cast<std::uint8_t>(scratch_ptr.getIdx()),
                               LowererHelperId::kReservationTable);
    cg.cbz(scratch_ptr, skip);
    cg.ubfx(cg.x16, cg.x17, 7U, 12U);
    cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
    cg.add(scratch_ptr, scratch_ptr,
           static_cast<std::uint32_t>(ReservationGranule::OffsetOfLseInFlight()));
    cg.movz(cg.w16, 1U);
    cg.ldaddal(cg.w16, cg.wzr, ptr(scratch_ptr));
    cg.L(skip);
  } else {
    cg.ubfx(cg.x16, cg.x17, 7U, 12U);
    policy_.EmitLoadHelperAddr(*this, static_cast<std::uint8_t>(scratch_ptr.getIdx()),
                               LowererHelperId::kReservationLseBase);
    cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
    cg.movz(cg.w16, 1U);
    cg.ldaddal(cg.w16, cg.wzr, ptr(scratch_ptr));
  }
}

template <typename RelocPolicy>
void A64HirInstructionLowerer<RelocPolicy>::EmitEndLseInFlight(
    const Xbyak_aarch64::XReg& scratch_ptr, bool bump_epoch) {
  using namespace Xbyak_aarch64;
  if (!policy_.HasReservationTable()) {
    return;
  }
  CodeGenerator& cg = Asm();
  // [CPU-NEW-03]: Optionally bump ReservationGranule::epoch (+8) via LDADDAL +1, then decrement
  // ReservationGranule::lse_in_flight (+4) via STADDL -1 (0xFFFFFFFFU) with release ordering AFTER
  // the epoch bump. Preserves x17 for EmitDirtyMarkAfterStore.
  Label skip;
  if constexpr (RelocPolicy::needs_null_reservation_guard) {
    policy_.EmitLoadHelperAddr(*this, static_cast<std::uint8_t>(scratch_ptr.getIdx()),
                               LowererHelperId::kReservationTable);
    cg.cbz(scratch_ptr, skip);
    cg.ubfx(cg.x16, cg.x17, 7U, 12U);
    cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
    cg.add(scratch_ptr, scratch_ptr,
           static_cast<std::uint32_t>(ReservationGranule::OffsetOfLseInFlight()));
  } else {
    cg.ubfx(cg.x16, cg.x17, 7U, 12U);
    policy_.EmitLoadHelperAddr(*this, static_cast<std::uint8_t>(scratch_ptr.getIdx()),
                               LowererHelperId::kReservationLseBase);
    cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
  }
  if (bump_epoch) {
    cg.add(scratch_ptr, scratch_ptr, 4U);  // &granule.epoch (+8)
    cg.movz(cg.x16, 1U);
    cg.ldaddal(cg.x16, cg.xzr, ptr(scratch_ptr));
    cg.sub(scratch_ptr, scratch_ptr, 4U);  // &granule.lse_in_flight (+4)
  }
  cg.movn(cg.w16, 0U);  // -1 (0xFFFFFFFFU)
  cg.staddl(cg.w16, ptr(scratch_ptr));
  if constexpr (RelocPolicy::needs_null_reservation_guard) {
    cg.L(skip);
  }
}

template <typename RelocPolicy>
bool A64HirInstructionLowerer<RelocPolicy>::EmitMemInstr(const hir::HIRInstr* instr) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;

  switch (op) {
    case hir::Opcode::kLoadContext: {
      if constexpr (RelocPolicy::supports_promoted_context) {
        if (policy_.TryEmitPromotedLoadContext(*this, instr)) {
          return true;
        }
      }
      const auto offset = static_cast<std::int64_t>(instr->src1.offset);
      const hir::HIRValue* dst = instr->dest;

      if (hir::IsIntegerType(dst->type)) {
        if (dst->type == hir::TypeName::kInt64) {
          const XReg d = DestGpr64(dst, cg.x16);
          EmitLoadContextRaw(offset, dst->type, static_cast<std::uint8_t>(d.getIdx()));
          CommitGpr(dst, d);
        } else {
          const WReg d = DestGpr32(dst, cg.w16);
          EmitLoadContextRaw(offset, dst->type, static_cast<std::uint8_t>(d.getIdx()));
          CommitGpr32(dst, d);
        }
      } else {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg d = DestVec(dst, tv.V());
        EmitLoadContextRaw(offset, dst->type, static_cast<std::uint8_t>(d.getIdx()));
        CommitVec(dst, d);
      }
      return true;
    }

    case hir::Opcode::kStoreContext: {
      if constexpr (RelocPolicy::supports_promoted_context) {
        if (policy_.TryEmitPromotedStoreContext(*this, instr)) {
          return true;
        }
      }
      const auto offset = static_cast<std::int64_t>(instr->src1.offset);
      const hir::HIRValue* val = instr->src2.value;

      if (hir::IsIntegerType(val->type)) {
        if (val->type == hir::TypeName::kInt64) {
          const XReg s = LoadGpr64(val, cg.x16);
          EmitStoreContextRaw(offset, val->type, static_cast<std::uint8_t>(s.getIdx()));
        } else {
          const WReg s = LoadGpr32(val, cg.w16);
          EmitStoreContextRaw(offset, val->type, static_cast<std::uint8_t>(s.getIdx()));
        }
      } else {
        ScopedTempVec tv(*this, 0U, 0U);
        const VReg s = LoadVec(val, tv.V());
        EmitStoreContextRaw(offset, val->type, static_cast<std::uint8_t>(s.getIdx()));
      }
      OnContextStoreFpcrCheck(offset);
      return true;
    }

    case hir::Opcode::kLoad: {
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      // CPU-OPT-6: Elide inline 0x7F range check + slow stub completely when [virtual_membase +
      // 0x7F000000, +16 MiB) is guarded with VM_PROT_NONE and A64ExceptionHandler is active!
      const bool check_mmio =
          !policy_.CanUseFastmemMmio() && policy_.HasMmioRead32() &&
          (dst->type == hir::TypeName::kInt32 || dst->type == hir::TypeName::kFloat32) &&
          !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      FastLabelId mmio_slow = k_invalid_fast_label;
      FastLabelId done_label = k_invalid_fast_label;

      if (check_mmio) {
        mmio_slow = AllocFastLabel();
        done_label = AllocFastLabel();
        cg.lsr(cg.w16, ea_w, 24U);
        cg.cmp(cg.w16, 0x7FU);
        EmitCondBranch(EQ, mmio_slow);
      }

      EmitTranslateEaToX17(ea_w, flags);

      switch (dst->type) {
        case hir::TypeName::kInt8: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.ldrb(d, ptr(cg.x20, cg.x17));
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt16: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.ldrh(d, ptr(cg.x20, cg.x17));
          if (be) {
            cg.rev16(d, d);
            cg.uxth(d, d);
          }
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt32: {
          const WReg d = DestGpr32(dst, cg.w16);
          cg.ldr(d, ptr(cg.x20, cg.x17));
          if (be) {
            cg.rev(d, d);
          }
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt64: {
          const XReg d = DestGpr64(dst, cg.x16);
          cg.ldr(d, ptr(cg.x20, cg.x17));
          if (be) {
            cg.rev(d, d);
          }
          CommitGpr(dst, d);
          break;
        }
        case hir::TypeName::kFloat32: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          if (be) {
            cg.ldr(cg.w16, ptr(cg.x20, cg.x17));
            cg.rev(cg.w16, cg.w16);
            cg.fmov(SRegFor(d.getIdx()), cg.w16);
          } else {
            cg.ldr(SRegFor(d.getIdx()), ptr(cg.x20, cg.x17));
          }
          CommitVec(dst, d);
          break;
        }
        case hir::TypeName::kFloat64: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          if (be) {
            cg.ldr(cg.x16, ptr(cg.x20, cg.x17));
            cg.rev(cg.x16, cg.x16);
            cg.fmov(DRegFor(d.getIdx()), cg.x16);
          } else {
            cg.ldr(DRegFor(d.getIdx()), ptr(cg.x20, cg.x17));
          }
          CommitVec(dst, d);
          break;
        }
        case hir::TypeName::kVec128: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          cg.ldr(QRegFor(d.getIdx()), ptr(cg.x20, cg.x17));
          if (be) {
            cg.rev32(d.b16, d.b16);
          }
          CommitVec(dst, d);
          break;
        }
        default:
          return false;
      }

      if (check_mmio) {
        BindFastLabel(done_label);
        const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/true);
        const std::uint32_t ea_reg_idx = ea_w.getIdx();
        DeferColdStub([this, dst, mmio_slow, done_label, live, ea_reg_idx, be]() {
          CodeGenerator& cold_cg = Asm();
          BindFastLabel(mmio_slow);
          const bool restore_fpcr_on_mmio =
              ModuleHasVmxFp() && CurrentFpcrMode() != FpcrMode::kScalar;
          if (ea_reg_idx != reg_idx_scratch1) {
            cold_cg.mov(cold_cg.w17, WRegFor(ea_reg_idx));
          }
          EmitPushLiveRegs(live);
          cold_cg.mov(cold_cg.w1, cold_cg.w17);
          if (restore_fpcr_on_mmio) {
            EmitSyncScalarFpcr();
          }
          policy_.EmitLoadHelperAddr(*this, 0U, LowererHelperId::kBackendPtr);
          policy_.EmitLoadHelperAddr(*this, 16U, LowererHelperId::kMmioRead32Fn);
          cold_cg.blr(cold_cg.x16);
          cold_cg.mov(cold_cg.w16, cold_cg.w0);
          if (!be) {
            cold_cg.rev(cold_cg.w16, cold_cg.w16);
          }
          EmitPopLiveRegs(live);
          if (dst->type == hir::TypeName::kFloat32) {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg d = DestVec(dst, tv.V());
            cold_cg.fmov(SRegFor(d.getIdx()), cold_cg.w16);
            CommitVec(dst, d);
          } else {
            CommitGpr32(dst, cold_cg.w16);
          }
          if (restore_fpcr_on_mmio && CurrentFpcrMode() == FpcrMode::kVmx) {
            EmitSyncVmxFpcr();
          }
          EmitFastB(done_label);
        });
      }
      return true;
    }

    case hir::Opcode::kStore: {
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* val = instr->src2.value;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool check_mmio =
          !policy_.CanUseFastmemMmio() && policy_.HasMmioWrite32() &&
          (val->type == hir::TypeName::kInt32 || val->type == hir::TypeName::kFloat32) &&
          !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      FastLabelId mmio_slow = k_invalid_fast_label;
      FastLabelId done_label = k_invalid_fast_label;

      if (check_mmio) {
        mmio_slow = AllocFastLabel();
        done_label = AllocFastLabel();
        cg.lsr(cg.w16, ea_w, 24U);
        cg.cmp(cg.w16, 0x7FU);
        EmitCondBranch(EQ, mmio_slow);
      }

      EmitTranslateEaToX17(ea_w, flags);

      const std::uint32_t access_bytes = hir::TypeByteSize(val->type);
      switch (val->type) {
        case hir::TypeName::kInt8: {
          const WReg s = LoadGpr32(val, cg.w16);
          cg.strb(s, ptr(cg.x20, cg.x17));
          break;
        }
        case hir::TypeName::kInt16: {
          const WReg s = LoadGpr32(val, cg.w16);
          if (be) {
            cg.rev16(cg.w16, s);
            cg.strh(cg.w16, ptr(cg.x20, cg.x17));
          } else {
            cg.strh(s, ptr(cg.x20, cg.x17));
          }
          break;
        }
        case hir::TypeName::kInt32: {
          const WReg s = LoadGpr32(val, cg.w16);
          if (be) {
            cg.rev(cg.w16, s);
            cg.str(cg.w16, ptr(cg.x20, cg.x17));
          } else {
            cg.str(s, ptr(cg.x20, cg.x17));
          }
          break;
        }
        case hir::TypeName::kInt64: {
          const XReg s = LoadGpr64(val, cg.x16);
          if (be) {
            cg.rev(cg.x16, s);
            cg.str(cg.x16, ptr(cg.x20, cg.x17));
          } else {
            cg.str(s, ptr(cg.x20, cg.x17));
          }
          break;
        }
        case hir::TypeName::kFloat32: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          if (be) {
            cg.fmov(cg.w16, SRegFor(s.getIdx()));
            cg.rev(cg.w16, cg.w16);
            cg.str(cg.w16, ptr(cg.x20, cg.x17));
          } else {
            cg.str(SRegFor(s.getIdx()), ptr(cg.x20, cg.x17));
          }
          break;
        }
        case hir::TypeName::kFloat64: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          if (be) {
            cg.fmov(cg.x16, DRegFor(s.getIdx()));
            cg.rev(cg.x16, cg.x16);
            cg.str(cg.x16, ptr(cg.x20, cg.x17));
          } else {
            cg.str(DRegFor(s.getIdx()), ptr(cg.x20, cg.x17));
          }
          break;
        }
        case hir::TypeName::kVec128: {
          ScopedTempVec tv0(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv0.V());
          if (be) {
            ScopedTempVec tv1(*this, RegBit(s), 1U);
            cg.rev32(tv1.V().b16, s.b16);
            cg.str(tv1.Q(), ptr(cg.x20, cg.x17));
          } else {
            cg.str(QRegFor(s.getIdx()), ptr(cg.x20, cg.x17));
          }
          break;
        }
        default:
          return false;
      }

      // STRICT STORE-BEFORE-DIRTY: mark 4 KiB dirty byte AFTER guest STR!
      EmitDirtyMarkAfterStore(ea_w, flags, access_bytes,
                              IsGuaranteedSinglePageAccess(ea_val, access_bytes));

      if (check_mmio) {
        BindFastLabel(done_label);
        const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/true);
        const std::uint32_t ea_reg_idx = ea_w.getIdx();
        DeferColdStub([this, val, mmio_slow, done_label, live, ea_reg_idx, be]() {
          CodeGenerator& cold_cg = Asm();
          BindFastLabel(mmio_slow);
          if (ea_reg_idx != reg_idx_scratch1) {
            cold_cg.mov(cold_cg.w17, WRegFor(ea_reg_idx));
          }
          if (val->type == hir::TypeName::kFloat32) {
            ScopedTempVec tv(*this, 0U, 0U);
            const VReg s = LoadVec(val, tv.V());
            cold_cg.fmov(cold_cg.w16, SRegFor(s.getIdx()));
          } else {
            const WReg s = LoadGpr32(val, cold_cg.w16);
            if (s.getIdx() != reg_idx_scratch0) {
              cold_cg.mov(cold_cg.w16, s);
            }
          }
          if (!be) {
            cold_cg.rev(cold_cg.w16, cold_cg.w16);
          }
          EmitPushLiveRegs(live);
          const bool restore_fpcr_on_mmio =
              ModuleHasVmxFp() && CurrentFpcrMode() != FpcrMode::kScalar;
          cold_cg.mov(cold_cg.w1, cold_cg.w17);
          cold_cg.mov(cold_cg.w2, cold_cg.w16);
          if (restore_fpcr_on_mmio) {
            EmitSyncScalarFpcr();
          }
          policy_.EmitLoadHelperAddr(*this, 0U, LowererHelperId::kBackendPtr);
          policy_.EmitLoadHelperAddr(*this, 16U, LowererHelperId::kMmioWrite32Fn);
          cold_cg.blr(cold_cg.x16);
          EmitPopLiveRegs(live);
          if (restore_fpcr_on_mmio && CurrentFpcrMode() == FpcrMode::kVmx) {
            EmitSyncVmxFpcr();
          }
          EmitFastB(done_label);
        });
      }
      return true;
    }

    case hir::Opcode::kMemsetZero128: {
      // Xenon dcbz128 -> Apple Silicon native DC ZVA scaled dynamically to DCZID_EL0 block size!
      const hir::HIRValue* ea_val = instr->src1.value;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitAndImmSafe(cg.w17, ea_w, ~0x7FU);
      EmitTranslateEaToX17(cg.w17, flags);
      cg.add(cg.x16, cg.x20, cg.x17);

      const std::uint32_t zva_block = features_.dczid_block_bytes;
      if (!features_.dczid_prohibited && zva_block > 0U && zva_block <= 128U &&
          (128U % zva_block) == 0U) {
        const std::uint32_t count = 128U / zva_block;
        for (std::uint32_t i = 0U; i < count; ++i) {
          if (i > 0U) {
            EmitAddImmSafe(cg.x16, cg.x16, static_cast<std::int64_t>(zva_block));
          }
          EmitDcZva(cg.x16);
        }
      } else {
        for (std::uint32_t off = 0U; off < 128U; off += 16U) {
          cg.stp(cg.xzr, cg.xzr, ptr(cg.x16, static_cast<std::int32_t>(off)));
        }
      }
      EmitDirtyMarkAfterStore(cg.w17, flags, 128U, /*single_page_guaranteed=*/true);
      return true;
    }

    case hir::Opcode::kLoadAcquireReserve: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);

      const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/true);
      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      if (ea_w.getIdx() != reg_idx_scratch1) {
        cg.mov(cg.w17, ea_w);
      }
      EmitSaveLiveRegs(live);

      policy_.EmitLoadHelperAddr(*this, 0U, LowererHelperId::kReservationTable);
      cg.mov(cg.x1, cg.x19);
      cg.mov(cg.w2, cg.w17);
      cg.mov(cg.w3, be ? 1U : 0U);
      policy_.EmitLoadHelperAddr(
          *this, 16U,
          is_64 ? LowererHelperId::kReserveLoad64Fn : LowererHelperId::kReserveLoad32Fn);
      cg.blr(cg.x16);

      cg.mov(cg.x16, cg.x0);
      EmitRestoreLiveRegs(live);
      if (is_64) {
        CommitGpr(dst, cg.x16);
      } else {
        CommitGpr32(dst, cg.w16);
      }
      return true;
    }

    case hir::Opcode::kStoreReleaseConditional: {
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* val = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (val->type == hir::TypeName::kInt64);

      const LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/true);
      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      if (ea_w.getIdx() != reg_idx_scratch1) {
        cg.mov(cg.w17, ea_w);
      }
      if (is_64) {
        const XReg v = LoadGpr64(val, cg.x16);
        if (v.getIdx() != reg_idx_scratch0) {
          cg.mov(cg.x16, v);
        }
      } else {
        const WReg v = LoadGpr32(val, cg.w16);
        if (v.getIdx() != reg_idx_scratch0) {
          cg.mov(cg.w16, v);
        }
      }
      EmitSaveLiveRegs(live);

      policy_.EmitLoadHelperAddr(*this, 0U, LowererHelperId::kReservationTable);
      cg.mov(cg.x1, cg.x19);
      cg.mov(cg.w2, cg.w17);
      if (is_64) {
        cg.mov(cg.x3, cg.x16);
      } else {
        cg.mov(cg.w3, cg.w16);
      }
      cg.mov(cg.w4, be ? 1U : 0U);
      policy_.EmitLoadHelperAddr(
          *this, 16U,
          is_64 ? LowererHelperId::kReserveStore64Fn : LowererHelperId::kReserveStore32Fn);
      cg.blr(cg.x16);

      cg.mov(cg.w16, cg.w0);
      EmitRestoreLiveRegs(live);
      CommitGpr32(dst, cg.w16);
      return true;
    }

    case hir::Opcode::kAtomicCompareExchange: {
      // Native ARM64 FEAT_LSE CASAL fast path with [CPU-NEW-03] lse_in_flight bracketing.
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* exp_val = instr->src2.value;
      const hir::HIRValue* des_val = instr->src3.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitTranslateEaToX17(ea_w, flags);

      ScopedTempGpr t_ptr(*this, 0U, 0U);
      ScopedTempGpr t_exp(*this, RegBit(t_ptr.X()), 1U);
      ScopedTempGpr t_des(*this, RegBit(t_ptr.X()) | RegBit(t_exp.X()), 2U);

      Label cas_failed;
      Label cas_done;
      if (is_64) {
        const XReg e = LoadGpr64(exp_val, t_exp.X());
        if (e.getIdx() != t_exp.Idx()) {
          cg.mov(t_exp.X(), e);
        }
        const XReg d_in = LoadGpr64(des_val, t_des.X());
        if (d_in.getIdx() != t_des.Idx()) {
          cg.mov(t_des.X(), d_in);
        }
        if (be) {
          cg.rev(t_exp.X(), t_exp.X());
          cg.rev(t_des.X(), t_des.X());
        }
        EmitBeginLseInFlight(t_ptr.X());
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        cg.mov(cg.x16, t_exp.X());
        cg.casal(t_exp.X(), t_des.X(), ptr(t_ptr.X()));
        cg.cmp(t_exp.X(), cg.x16);
        cg.b(NE, cas_failed);
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
        EmitDirtyMarkAfterStore(ea_w, flags, 8U, IsGuaranteedSinglePageAccess(ea_val, 8U));
        cg.b(cas_done);
        cg.L(cas_failed);
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/false);
        cg.L(cas_done);
        if (be) {
          cg.rev(t_exp.X(), t_exp.X());
        }
        CommitGpr(dst, t_exp.X());
      } else {
        const WReg e = LoadGpr32(exp_val, t_exp.W());
        if (e.getIdx() != t_exp.Idx()) {
          cg.mov(t_exp.W(), e);
        }
        const WReg d_in = LoadGpr32(des_val, t_des.W());
        if (d_in.getIdx() != t_des.Idx()) {
          cg.mov(t_des.W(), d_in);
        }
        if (be) {
          cg.rev(t_exp.W(), t_exp.W());
          cg.rev(t_des.W(), t_des.W());
        }
        EmitBeginLseInFlight(t_ptr.X());
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        cg.mov(cg.w16, t_exp.W());
        cg.casal(t_exp.W(), t_des.W(), ptr(t_ptr.X()));
        cg.cmp(t_exp.W(), cg.w16);
        cg.b(NE, cas_failed);
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
        EmitDirtyMarkAfterStore(ea_w, flags, 4U, IsGuaranteedSinglePageAccess(ea_val, 4U));
        cg.b(cas_done);
        cg.L(cas_failed);
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/false);
        cg.L(cas_done);
        if (be) {
          cg.rev(t_exp.W(), t_exp.W());
        }
        CommitGpr32(dst, t_exp.W());
      }
      return true;
    }

    case hir::Opcode::kAtomicAdd: {
      // Native ARM64 FEAT_LSE LDADDAL (LE) or CASAL loop (BE)!
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* delta_val = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);
      const std::uint32_t access_bytes = is_64 ? 8U : 4U;
      const bool single_page = IsGuaranteedSinglePageAccess(ea_val, access_bytes);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitTranslateEaToX17(ea_w, flags);

      ScopedTempGpr t_ptr(*this, 0U, 0U);
      ScopedTempGpr t_old(*this, RegBit(t_ptr.X()), 1U);
      ScopedTempGpr t_delta(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()), 2U);

      if (!be) {
        if (is_64) {
          const XReg delta = LoadGpr64(delta_val, t_delta.X());
          EmitBeginLseInFlight(t_ptr.X());
          cg.add(t_ptr.X(), cg.x20, cg.x17);
          cg.ldaddal(delta, t_old.X(), ptr(t_ptr.X()));
          EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
          EmitDirtyMarkAfterStore(ea_w, flags, 8U, single_page);
          CommitGpr(dst, t_old.X());
        } else {
          const WReg delta = LoadGpr32(delta_val, t_delta.W());
          EmitBeginLseInFlight(t_ptr.X());
          cg.add(t_ptr.X(), cg.x20, cg.x17);
          cg.ldaddal(delta, t_old.W(), ptr(t_ptr.X()));
          EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
          EmitDirtyMarkAfterStore(ea_w, flags, 4U, single_page);
          CommitGpr32(dst, t_old.W());
        }
      } else {
        ScopedTempGpr t_new(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()) | RegBit(t_delta.X()), 3U);
        // [S7-CPU-06]: Guard the speculative initial LDR against 0x7Fxxxxxx MMIO (including
        // boundary straddles into 0x7F000000) so TryPrepareFastmemMmioTrap never executes a
        // spurious MMIO FIFO read before CASAL faults!
        auto emit_mmio_guard_before_speculative_ldr = [&]() {
          if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow)) {
            return;
          }
          Label is_mmio;
          Label not_mmio;
          cg.lsr(cg.x16, cg.x17, 24U);
          cg.cmp(cg.x16, 0x7FU);
          cg.b(EQ, is_mmio);
          cg.add(cg.x16, cg.x17, access_bytes - 1U);
          cg.lsr(cg.x16, cg.x16, 24U);
          cg.cmp(cg.x16, 0x7FU);
          cg.b(NE, not_mmio);
          cg.L(is_mmio);
          cg.add(t_ptr.X(), cg.x20, cg.x17);
          cg.mov(t_old.X(), cg.xzr);
          if (is_64) {
            cg.casal(t_old.X(), t_old.X(), ptr(t_ptr.X()));
          } else {
            cg.casal(t_old.W(), t_old.W(), ptr(t_ptr.X()));
          }
          cg.L(not_mmio);
        };
        Label retry;
        if (is_64) {
          const XReg delta = LoadGpr64(delta_val, t_delta.X());
          emit_mmio_guard_before_speculative_ldr();
          // [S6-CPU-03]: Speculative initial LDR BEFORE EmitBeginLseInFlight so any fault
          // on the plain load happens with lse_in_flight == 0!
          cg.ldr(t_old.X(), ptr(cg.x20, cg.x17));
          EmitBeginLseInFlight(t_ptr.X());
          cg.add(t_ptr.X(), cg.x20, cg.x17);
          cg.L(retry);
          cg.rev(cg.x16, t_old.X());
          cg.add(t_new.X(), cg.x16, delta);
          cg.rev(t_new.X(), t_new.X());
          cg.mov(cg.x16, t_old.X());
          cg.casal(t_old.X(), t_new.X(), ptr(t_ptr.X()));
          cg.cmp(t_old.X(), cg.x16);
          cg.b(NE, retry);
          cg.rev(t_old.X(), t_old.X());
          EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
          EmitDirtyMarkAfterStore(ea_w, flags, 8U, single_page);
          CommitGpr(dst, t_old.X());
        } else {
          const WReg delta = LoadGpr32(delta_val, t_delta.W());
          emit_mmio_guard_before_speculative_ldr();
          // [S6-CPU-03]: Speculative initial LDR BEFORE EmitBeginLseInFlight so any fault
          // on the plain load happens with lse_in_flight == 0!
          cg.ldr(t_old.W(), ptr(cg.x20, cg.x17));
          EmitBeginLseInFlight(t_ptr.X());
          cg.add(t_ptr.X(), cg.x20, cg.x17);
          cg.L(retry);
          cg.rev(cg.w16, t_old.W());
          cg.add(t_new.W(), cg.w16, delta);
          cg.rev(t_new.W(), t_new.W());
          cg.mov(cg.w16, t_old.W());
          cg.casal(t_old.W(), t_new.W(), ptr(t_ptr.X()));
          cg.cmp(t_old.W(), cg.w16);
          cg.b(NE, retry);
          cg.rev(t_old.W(), t_old.W());
          EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
          EmitDirtyMarkAfterStore(ea_w, flags, 4U, single_page);
          CommitGpr32(dst, t_old.W());
        }
      }
      return true;
    }

    case hir::Opcode::kAtomicExchange: {
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* des_val = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);
      const std::uint32_t access_bytes = is_64 ? 8U : 4U;
      const bool single_page = IsGuaranteedSinglePageAccess(ea_val, access_bytes);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitTranslateEaToX17(ea_w, flags);

      ScopedTempGpr t_ptr(*this, 0U, 0U);
      ScopedTempGpr t_old(*this, RegBit(t_ptr.X()), 1U);
      ScopedTempGpr t_des(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()), 2U);

      if (is_64) {
        const XReg d_in = LoadGpr64(des_val, t_des.X());
        if (d_in.getIdx() != t_des.Idx()) {
          cg.mov(t_des.X(), d_in);
        }
        if (be) {
          cg.rev(t_des.X(), t_des.X());
        }
        EmitBeginLseInFlight(t_ptr.X());
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        cg.swpal(t_des.X(), t_old.X(), ptr(t_ptr.X()));
        if (be) {
          cg.rev(t_old.X(), t_old.X());
        }
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
        EmitDirtyMarkAfterStore(ea_w, flags, 8U, single_page);
        CommitGpr(dst, t_old.X());
      } else {
        const WReg d_in = LoadGpr32(des_val, t_des.W());
        if (d_in.getIdx() != t_des.Idx()) {
          cg.mov(t_des.W(), d_in);
        }
        if (be) {
          cg.rev(t_des.W(), t_des.W());
        }
        EmitBeginLseInFlight(t_ptr.X());
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        cg.swpal(t_des.W(), t_old.W(), ptr(t_ptr.X()));
        if (be) {
          cg.rev(t_old.W(), t_old.W());
        }
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
        EmitDirtyMarkAfterStore(ea_w, flags, 4U, single_page);
        CommitGpr32(dst, t_old.W());
      }
      return true;
    }

    case hir::Opcode::kAtomicOr:
    case hir::Opcode::kAtomicAnd:
    case hir::Opcode::kAtomicXor: {
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* mask_val = instr->src2.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);
      const std::uint32_t access_bytes = is_64 ? 8U : 4U;
      const bool single_page = IsGuaranteedSinglePageAccess(ea_val, access_bytes);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitTranslateEaToX17(ea_w, flags);

      ScopedTempGpr t_ptr(*this, 0U, 0U);
      ScopedTempGpr t_old(*this, RegBit(t_ptr.X()), 1U);
      ScopedTempGpr t_mask(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()), 2U);

      if (is_64) {
        const XReg m_in = LoadGpr64(mask_val, t_mask.X());
        if (op == hir::Opcode::kAtomicAnd) {
          cg.mvn(t_mask.X(), m_in);
        } else if (m_in.getIdx() != t_mask.Idx()) {
          cg.mov(t_mask.X(), m_in);
        }
        if (be) {
          cg.rev(t_mask.X(), t_mask.X());
        }
        EmitBeginLseInFlight(t_ptr.X());
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        if (op == hir::Opcode::kAtomicOr) {
          cg.ldsetal(t_mask.X(), t_old.X(), ptr(t_ptr.X()));
        } else if (op == hir::Opcode::kAtomicAnd) {
          cg.ldclral(t_mask.X(), t_old.X(), ptr(t_ptr.X()));
        } else {
          cg.ldeoral(t_mask.X(), t_old.X(), ptr(t_ptr.X()));
        }
        if (be) {
          cg.rev(t_old.X(), t_old.X());
        }
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
        EmitDirtyMarkAfterStore(ea_w, flags, 8U, single_page);
        CommitGpr(dst, t_old.X());
      } else {
        const WReg m_in = LoadGpr32(mask_val, t_mask.W());
        if (op == hir::Opcode::kAtomicAnd) {
          cg.mvn(t_mask.W(), m_in);
        } else if (m_in.getIdx() != t_mask.Idx()) {
          cg.mov(t_mask.W(), m_in);
        }
        if (be) {
          cg.rev(t_mask.W(), t_mask.W());
        }
        EmitBeginLseInFlight(t_ptr.X());
        cg.add(t_ptr.X(), cg.x20, cg.x17);
        if (op == hir::Opcode::kAtomicOr) {
          cg.ldsetal(t_mask.W(), t_old.W(), ptr(t_ptr.X()));
        } else if (op == hir::Opcode::kAtomicAnd) {
          cg.ldclral(t_mask.W(), t_old.W(), ptr(t_ptr.X()));
        } else {
          cg.ldeoral(t_mask.W(), t_old.W(), ptr(t_ptr.X()));
        }
        if (be) {
          cg.rev(t_old.W(), t_old.W());
        }
        EmitEndLseInFlight(t_ptr.X(), /*bump_epoch=*/true);
        EmitDirtyMarkAfterStore(ea_w, flags, 4U, single_page);
        CommitGpr32(dst, t_old.W());
      }
      return true;
    }

    case hir::Opcode::kFence: {
      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitFlushModifiedPromoted(*this);
      }
      const auto kind = static_cast<hir::FenceKind>(instr->flags & 0xFFU);
      switch (kind) {
        case hir::FenceKind::kFull:
        case hir::FenceKind::kLight:
          cg.dmb(ISH);
          break;
        case hir::FenceKind::kDevice:
          cg.dmb(ISHST);
          break;
        case hir::FenceKind::kInstruction:
          cg.isb(SY);
          cg.dmb(ISHLD);
          break;
      }
      if constexpr (RelocPolicy::supports_promoted_context) {
        policy_.EmitLoadAllPromoted(*this);
      }
      return true;
    }

    case hir::Opcode::kLoadClock: {
      // CPU-OPT-9 / S6-CPU-06: Lock-free inline Apple Silicon CNTVCT_EL0 -> 49.875 MHz Xenon mftb!
      // Exact identity: 49,875,000 / 24,000,000 == 133 / 64 == (* 133) >> 6.
      const FastLabelId cold_clock = AllocFastLabel();
      const FastLabelId join_commit = AllocFastLabel();

      std::uint32_t temp_mask = 0U;
      {
        ScopedTempGpr t0(*this, 0U, 0U);
        ScopedTempGpr t1(*this, RegBit(t0.X()), 1U);
        ScopedTempGpr t2(*this, RegBit(t0.X()) | RegBit(t1.X()), 2U);
        temp_mask = RegBit(t0.X()) | RegBit(t1.X()) | RegBit(t2.X());

        if constexpr (RelocPolicy::dynamic_clock_freq_check) {
          EmitMrsCntfrq(cg.x16);
          EmitLoadImm64(cg.x17, base::apple_silicon_cntfrq_hz);
          cg.cmp(cg.x16, cg.x17);
          EmitCondBranch(NE, cold_clock);
        }

        policy_.EmitLoadHelperAddr(*this, static_cast<std::uint8_t>(t0.Idx()),
                                   LowererHelperId::kClockFastStatePtr);
        cg.ldar(t1.X(), ptr(t0.X()));  // seq1 (even == uncontended)
        EmitTstImmSafe(t1.X(), 1U);
        EmitCondBranch(NE, cold_clock);

        cg.ldr(cg.w16, ptr(t0.X(), 8U));  // fast_inline_ok
        cg.cmp(cg.w16, 0U);
        EmitCondBranch(EQ, cold_clock);

        cg.isb(SY);
        EmitMrsCntvct(cg.x17);             // host_now
        cg.ldr(cg.x16, ptr(t0.X(), 16U));  // base_host_counter
        cg.subs(cg.x17, cg.x17, cg.x16);
        cg.csel(cg.x17, cg.x17, cg.xzr, HI);  // delta = max(host_now - base, 0)

        // Compute 128-bit ((acc_133 + delta * 133) >> 6) -> x16 while preserving t0 = &fast_inline_
        // and t1 = seq_before for the pre- and post-LDUMAXAL generation guard ([P1-BASE-07]).
        EmitLoadImm64(cg.x16, base::guest_tick_ratio_num);  // 133
        cg.umulh(t2.X(), cg.x17, cg.x16);                   // t2 = hi(delta * 133)
        cg.mul(cg.x17, cg.x17, cg.x16);                     // x17 = lo(delta * 133)
        cg.ldr(cg.x16, ptr(t0.X(), 24U));                   // acc_133_lo
        cg.adds(cg.x17, cg.x17, cg.x16);                    // x17 = lo(sum), C = carry
        cg.ldr(cg.x16, ptr(t0.X(), 32U));                   // acc_133_hi (does not touch flags)
        cg.adc(cg.x16, t2.X(), cg.x16);                     // x16 = hi(sum)
        cg.extr(cg.x16, cg.x16, cg.x17, base::guest_tick_ratio_shift);  // x16 = ticks (>> 6)

        cg.dmb(ISHLD);
        cg.ldr(t2.X(), ptr(t0.X()));  // seq2
        cg.cmp(t1.X(), t2.X());
        EmitCondBranch(NE, cold_clock);

        policy_.EmitLoadHelperAddr(*this, static_cast<std::uint8_t>(t2.Idx()),
                                   LowererHelperId::kClockLastTicksPtr);
        // [P1-BASE-07]: Verify seq == seq_before right before and after LDUMAXAL so a racing
        // GuestClock::Reset() can never have its monotonic floor poisoned by a pre-Reset tick!
        cg.ldar(cg.x17, ptr(t0.X()));
        cg.cmp(cg.x17, t1.X());
        EmitCondBranch(NE, cold_clock);
        cg.ldumaxal(cg.x16, cg.x17, ptr(t2.X()));
        cg.cmp(cg.x16, cg.x17);
        cg.csel(cg.x16, cg.x16, cg.x17, HI);
        cg.ldar(cg.x17, ptr(t0.X()));
        cg.cmp(cg.x17, t1.X());
        EmitCondBranch(NE, cold_clock);

        BindFastLabel(join_commit);
      }

      LiveSaveState live = ComputeLiveAcross(instr, /*is_cpp_helper=*/true);
      live.gpr_mask &= ~temp_mask;
      DeferColdStub([this, cold_clock, join_commit, live]() {
        CodeGenerator& cold_cg = Asm();
        BindFastLabel(cold_clock);
        // LoadClock helper is 100% integer (__uint128_t), so guest FPCR stays untouched.
        EmitPushLiveRegs(live);
        policy_.EmitLoadHelperAddr(*this, 16U, LowererHelperId::kLoadClockFn);
        cold_cg.blr(cold_cg.x16);
        cold_cg.mov(cold_cg.x16, cold_cg.x0);
        EmitPopLiveRegs(live);
        EmitFastB(join_commit);
      });

      CommitGpr(instr->dest, cg.x16);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
