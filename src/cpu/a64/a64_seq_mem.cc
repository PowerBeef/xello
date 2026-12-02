// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/mmio.h"

#include <cstdint>

namespace xello::cpu::a64 {

namespace {

using namespace Xbyak_aarch64;

[[nodiscard]] std::uint32_t RegBit(const Reg& reg) noexcept {
  const std::uint32_t idx = reg.getIdx();
  return idx < 32U ? (1U << idx) : 0U;
}

extern "C" std::uint64_t XelloA64LoadClockHelper() noexcept {
  return base::QueryGuestTickCount();
}

}  // namespace

void A64Emitter::EmitTranslateEaToX17(const WReg& ea_w, hir::MemFlags flags) {
  CodeGenerator& cg = Asm();
  // Always zero-extend 32-bit guest EA into 64-bit x17.
  if (ea_w.getIdx() != reg_idx_scratch1) {
    cg.mov(cg.w17, ea_w);
  } else {
    cg.mov(cg.w17, cg.w17);
  }

  // Elide branchless 0xE0000000 +0x1000 prefix whenever HIR proved ea < 0xE0000000.
  if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow) ||
      hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
    return;
  }

  // Verified 64-bit branchless 0xE0000000 (+0x1000) translation:
  //   top 3 bits == 7 iff ea in [0xE0000000, 0xFFFFFFFF].
  //   64-bit add #0x1000 prevents 0xFFFFF000 wrap-to-zero (lands cleanly in 16 KiB guard tail).
  cg.lsr(cg.w16, cg.w17, 29U);
  cg.cmp(cg.w16, 7U);
  cg.add(cg.x16, cg.x17, 1U, 12U);
  cg.csel(cg.x17, cg.x16, cg.x17, EQ);
}

void A64Emitter::EmitDirtyMarkAfterStore(const WReg& /*ea_w*/, hir::MemFlags flags,
                                         std::uint32_t access_bytes, bool single_page_guaranteed) {
  CodeGenerator& cg = Asm();

  // Elide dirty marking completely when HIR statically proved ea < 0xA0000000.
  if (hir::HasMemFlag(flags, hir::MemFlags::kKnownVirtualLow)) {
    return;
  }

  // CPU-OPT-12: When access_bytes <= 1 OR the store is proven naturally aligned / within a single
  // 4 KiB page (e.g. stvx & ~0xF, dcbz128 & ~0x7F, constant aligned stores), it can NEVER cross a
  // 4 KiB boundary (including 0xA0000000), so emit 1 single STLRB dirty mark instead of 2!
  const bool multi_page = !single_page_guaranteed && (access_bytes > 1U);

  Label skip_dirty;
  if (!hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
    // Guard unproven stores so virtual-heap / XEX writes strictly below 0xA0000000 never dirty RAM.
    // Check the LAST touched byte (x17 + access_bytes - 1) only when store may straddle a 4 KiB
    // boundary (BUG-06).
    if (multi_page) {
      EmitAddImmSafe(cg.x16, cg.x17, static_cast<std::int64_t>(access_bytes - 1U));
      cg.lsr(cg.x16, cg.x16, 29U);
    } else {
      cg.lsr(cg.x16, cg.x17, 29U);
    }
    cg.cmp(cg.x16, 5U);
    cg.b(LO, skip_dirty);
  }

  // Strict store-before-dirty with release ordering (C-6): STLRB WZR, [x16] guarantees the
  // preceding guest STR / DC ZVA / LSE store is globally visible before GPU SWPALB can observe
  // dirty == 0 and flip the byte back to 1.
  // Polarity: 0x00 = dirty (all 8 consumers), 0xFF = clean in x22 = dirty_pages[131072].
  cg.ubfx(cg.x16, cg.x17, 12U, 17U);
  cg.add(cg.x16, cg.x22, cg.x16);
  cg.stlrb(cg.wzr, ptr(cg.x16));
  if (multi_page) {
    EmitAddImmSafe(cg.x16, cg.x17, static_cast<std::int64_t>(access_bytes - 1U));
    cg.ubfx(cg.x16, cg.x16, 12U, 17U);
    cg.add(cg.x16, cg.x22, cg.x16);
    cg.stlrb(cg.wzr, ptr(cg.x16));
  }

  if (!hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect)) {
    cg.L(skip_dirty);
  }
}

void A64Emitter::EmitBeginLseInFlight(const XReg& scratch_ptr) {
  if (env_.reservation_table == nullptr) {
    return;
  }
  CodeGenerator& cg = Asm();
  // [CPU-NEW-03]: Increment ReservationGranule::lse_in_flight (+4) via LDADDAL +1 BEFORE the
  // inline FEAT_LSE RMW so concurrent Acquire32/64 & cross-offset CommitAndStore32/64 drain active
  // LSE writers under granule.Lock(). Preserves x17 (translated guest offset).
  cg.ubfx(cg.x16, cg.x17, 7U, 12U);
  EmitLoadImm64(scratch_ptr,
                reinterpret_cast<std::uintptr_t>(env_.reservation_table->granules_raw()) +
                    ReservationGranule::OffsetOfLseInFlight());
  cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
  cg.movz(cg.w16, 1U);
  cg.ldaddal(cg.w16, cg.wzr, ptr(scratch_ptr));
}

void A64Emitter::EmitEndLseInFlight(const XReg& scratch_ptr, bool bump_epoch) {
  if (env_.reservation_table == nullptr) {
    return;
  }
  CodeGenerator& cg = Asm();
  // [CPU-NEW-03]: Optionally bump ReservationGranule::epoch (+8) via LDADDAL +1, then decrement
  // ReservationGranule::lse_in_flight (+4) via STADDL -1 (0xFFFFFFFFU) with release ordering AFTER
  // the epoch bump. Preserves x17 for EmitDirtyMarkAfterStore.
  cg.ubfx(cg.x16, cg.x17, 7U, 12U);
  EmitLoadImm64(scratch_ptr,
                reinterpret_cast<std::uintptr_t>(env_.reservation_table->granules_raw()) +
                    ReservationGranule::OffsetOfLseInFlight());
  cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
  if (bump_epoch) {
    cg.add(scratch_ptr, scratch_ptr, 4U);  // &granule.epoch (+8)
    cg.movz(cg.x16, 1U);
    cg.ldaddal(cg.x16, cg.xzr, ptr(scratch_ptr));
    cg.sub(scratch_ptr, scratch_ptr, 4U);  // &granule.lse_in_flight (+4)
  }
  cg.movn(cg.w16, 0U);  // -1 (0xFFFFFFFFU)
  cg.staddl(cg.w16, ptr(scratch_ptr));
}

void A64Emitter::EmitBumpReservationEpochAfterLse(const XReg& scratch_ptr) {
  EmitEndLseInFlight(scratch_ptr, /*bump_epoch=*/true);
}

bool A64Emitter::EmitMemInstr(const hir::HIRInstr* instr) {
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;

  switch (op) {
    case hir::Opcode::kLoadContext: {
      const auto offset = static_cast<std::int64_t>(instr->src1.offset);
      const hir::HIRValue* dst = instr->dest;

      switch (dst->type) {
        case hir::TypeName::kInt8: {
          const WReg d = DestGpr32(dst, cg.w16);
          EmitLdrOffsetSafe(d, cg.x19, offset, 1U);
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt16: {
          const WReg d = DestGpr32(dst, cg.w16);
          EmitLdrOffsetSafe(d, cg.x19, offset, 2U);
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt32: {
          const WReg d = DestGpr32(dst, cg.w16);
          EmitLdrOffsetSafe(d, cg.x19, offset, 4U);
          CommitGpr32(dst, d);
          break;
        }
        case hir::TypeName::kInt64: {
          const XReg d = DestGpr64(dst, cg.x16);
          EmitLdrOffsetSafe(d, cg.x19, offset);
          CommitGpr(dst, d);
          break;
        }
        case hir::TypeName::kFloat32: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          EmitLdrOffsetSafe(SRegFor(d.getIdx()), cg.x19, offset);
          CommitVec(dst, d);
          break;
        }
        case hir::TypeName::kFloat64: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          EmitLdrOffsetSafe(DRegFor(d.getIdx()), cg.x19, offset);
          CommitVec(dst, d);
          break;
        }
        case hir::TypeName::kVec128: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          EmitLdrOffsetSafe(QRegFor(d.getIdx()), cg.x19, offset);
          CommitVec(dst, d);
          break;
        }
        default:
          return false;
      }
      return true;
    }

    case hir::Opcode::kStoreContext: {
      const auto offset = static_cast<std::int64_t>(instr->src1.offset);
      const hir::HIRValue* val = instr->src2.value;

      switch (val->type) {
        case hir::TypeName::kInt8: {
          const WReg s = LoadGpr32(val, cg.w16);
          EmitStrOffsetSafe(s, cg.x19, offset, 1U);
          break;
        }
        case hir::TypeName::kInt16: {
          const WReg s = LoadGpr32(val, cg.w16);
          EmitStrOffsetSafe(s, cg.x19, offset, 2U);
          break;
        }
        case hir::TypeName::kInt32: {
          const WReg s = LoadGpr32(val, cg.w16);
          EmitStrOffsetSafe(s, cg.x19, offset, 4U);
          break;
        }
        case hir::TypeName::kInt64: {
          const XReg s = LoadGpr64(val, cg.x16);
          EmitStrOffsetSafe(s, cg.x19, offset);
          break;
        }
        case hir::TypeName::kFloat32: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          EmitStrOffsetSafe(SRegFor(s.getIdx()), cg.x19, offset);
          break;
        }
        case hir::TypeName::kFloat64: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          EmitStrOffsetSafe(DRegFor(s.getIdx()), cg.x19, offset);
          break;
        }
        case hir::TypeName::kVec128: {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          EmitStrOffsetSafe(QRegFor(s.getIdx()), cg.x19, offset);
          break;
        }
        default:
          return false;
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
          !CanUseFastmemMmio() && (env_.mmio_read32_fn != nullptr) &&
          (dst->type == hir::TypeName::kInt32 || dst->type == hir::TypeName::kFloat32) &&
          !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      Label* mmio_slow = nullptr;
      Label* done_label = nullptr;

      if (check_mmio) {
        mmio_slow = &NewColdLabel();
        done_label = &NewColdLabel();
        // Fallback when exception handler is disabled: branch to self-saving post-epilogue stub.
        cg.lsr(cg.w16, ea_w, 24U);
        cg.cmp(cg.w16, 0x7FU);
        EmitCondBranch(EQ, *mmio_slow);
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
            // Xenia/Xenon 32-bit word big-endian swap: REV32 on 16 bytes.
            cg.rev32(d.b16, d.b16);
          }
          CommitVec(dst, d);
          break;
        }
        default:
          return false;
      }

      if (check_mmio) {
        cg.L(*done_label);
        const LiveSaveState live = ComputeLiveAcross(instr);
        const std::uint32_t ea_reg_idx = ea_w.getIdx();
        DeferColdStub([this, dst, mmio_slow, done_label, live, ea_reg_idx, be]() {
          CodeGenerator& cold_cg = Asm();
          cold_cg.L(*mmio_slow);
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
          EmitLoadImm64(cold_cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
          EmitLoadImm64(cold_cg.x16, reinterpret_cast<std::uintptr_t>(env_.mmio_read32_fn));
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
          cold_cg.b(*done_label);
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
          !CanUseFastmemMmio() && (env_.mmio_write32_fn != nullptr) &&
          (val->type == hir::TypeName::kInt32 || val->type == hir::TypeName::kFloat32) &&
          !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      Label* mmio_slow = nullptr;
      Label* done_label = nullptr;

      if (check_mmio) {
        mmio_slow = &NewColdLabel();
        done_label = &NewColdLabel();
        cg.lsr(cg.w16, ea_w, 24U);
        cg.cmp(cg.w16, 0x7FU);
        EmitCondBranch(EQ, *mmio_slow);
      }

      EmitTranslateEaToX17(ea_w, flags);

      // x17 now holds the translated 64-bit guest offset; x16 is free for loading/swapping val!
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
        cg.L(*done_label);
        const LiveSaveState live = ComputeLiveAcross(instr);
        const std::uint32_t ea_reg_idx = ea_w.getIdx();
        DeferColdStub([this, val, mmio_slow, done_label, live, ea_reg_idx, be]() {
          CodeGenerator& cold_cg = Asm();
          cold_cg.L(*mmio_slow);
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
          EmitLoadImm64(cold_cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
          EmitLoadImm64(cold_cg.x16, reinterpret_cast<std::uintptr_t>(env_.mmio_write32_fn));
          cold_cg.blr(cold_cg.x16);
          EmitPopLiveRegs(live);
          if (restore_fpcr_on_mmio && CurrentFpcrMode() == FpcrMode::kVmx) {
            EmitSyncVmxFpcr();
          }
          cold_cg.b(*done_label);
        });
      }
      return true;
    }

    case hir::Opcode::kMemsetZero128: {
      // Xenon dcbz128 -> Apple Silicon native DC ZVA scaled dynamically to DCZID_EL0 block size!
      // On Apple M3..M6, DCZID_EL0.BS == 4 (64-byte DC ZVA block), so 2x DC ZVA zeroes exact 128 B.
      const hir::HIRValue* ea_val = instr->src1.value;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      // Align guest EA down to 128-byte cache line boundary.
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
        // Fallback when DC ZVA is prohibited or block > 128 B: 8x STP XZR, XZR = 128 B.
        for (std::uint32_t off = 0U; off < 128U; off += 16U) {
          cg.stp(cg.xzr, cg.xzr, ptr(cg.x16, static_cast<std::int32_t>(off)));
        }
      }
      // Strict store-before-dirty: mark physical page dirty AFTER DC ZVA!
      // EA was explicitly masked & ~0x7FU (128 B aligned), which can never cross a 4 KiB page.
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

      const LiveSaveState live = ComputeLiveAcross(instr);
      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      if (ea_w.getIdx() != reg_idx_scratch1) {
        cg.mov(cg.w17, ea_w);
      }
      EmitSaveLiveRegs(live);

      EmitLoadImm64(cg.x0, reinterpret_cast<std::uintptr_t>(env_.reservation_table));
      cg.mov(cg.x1, cg.x19);
      cg.mov(cg.w2, cg.w17);
      cg.mov(cg.w3, be ? 1U : 0U);
      const auto helper_addr = is_64 ? reinterpret_cast<std::uintptr_t>(&XelloA64ReserveLoad64)
                                     : reinterpret_cast<std::uintptr_t>(&XelloA64ReserveLoad32);
      EmitLoadImm64(cg.x16, helper_addr);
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

      const LiveSaveState live = ComputeLiveAcross(instr);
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

      EmitLoadImm64(cg.x0, reinterpret_cast<std::uintptr_t>(env_.reservation_table));
      cg.mov(cg.x1, cg.x19);
      cg.mov(cg.w2, cg.w17);
      if (is_64) {
        cg.mov(cg.x3, cg.x16);
      } else {
        cg.mov(cg.w3, cg.w16);
      }
      cg.mov(cg.w4, be ? 1U : 0U);
      const auto helper_addr = is_64 ? reinterpret_cast<std::uintptr_t>(&XelloA64ReserveStore64)
                                     : reinterpret_cast<std::uintptr_t>(&XelloA64ReserveStore32);
      EmitLoadImm64(cg.x16, helper_addr);
      cg.blr(cg.x16);

      cg.mov(cg.w16, cg.w0);
      EmitRestoreLiveRegs(live);
      CommitGpr32(dst, cg.w16);
      return true;
    }

    case hir::Opcode::kAtomicCompareExchange: {
      // Native ARM64 FEAT_LSE CASAL fast path!
      // [CPU-NEW-03]: Bracket with `lse_in_flight` (+1 / -1); when `old != expected`, skip BOTH
      // epoch bump AND dirty-page mark so failed CAS probes never kill sibling LL/SC reservations
      // or dirty physical pages!
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* exp_val = instr->src2.value;
      const hir::HIRValue* des_val = instr->src3.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitTranslateEaToX17(ea_w, flags);

      // Materialize inputs first, then reuse t_ptr for EmitBeginLseInFlight before computing
      // x20+x17.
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
        // Big-endian atomic add via inline FEAT_LSE CASAL retry loop.
        ScopedTempGpr t_new(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()) | RegBit(t_delta.X()), 3U);
        Label retry;
        if (is_64) {
          const XReg delta = LoadGpr64(delta_val, t_delta.X());
          // [S6-CPU-03]: Speculative initial LDR BEFORE EmitBeginLseInFlight so any fault or
          // 0x7F fastmem trap on the plain load happens with lse_in_flight == 0!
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
          // [S6-CPU-03]: Speculative initial LDR BEFORE EmitBeginLseInFlight so any fault or
          // 0x7F fastmem trap on the plain load happens with lse_in_flight == 0!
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
      // Native ARM64 FEAT_LSE SWPAL fast path!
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
      // CPU-OPT-2: Single-instruction lock-free ARM64 FEAT_LSE LDSETAL / LDCLRAL / LDEORAL!
      // Works for both LE and BE because bitwise OR/AND/XOR commute with byte-swapping!
      // Note: kAtomicAnd takes positive AND mask (*ptr &= mask), so LDCLRAL clears (~mask).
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
      return true;
    }

    case hir::Opcode::kLoadClock: {
      // CPU-OPT-9: Lock-free inline Apple Silicon CNTVCT_EL0 -> 49.875 MHz Xenon mftb fast path!
      // Exact identity: 49,875,000 / 24,000,000 == 133 / 64 == (* 133) >> 6 (0 drift, 0 FpcrMode
      // switch, 0 LiveSaveState stack traffic, and 0 helper_save_area_ bloat). Falls back to a
      // post-epilogue self-saving cold stub ONLY when paused, time-scaled (!= 1.0x), or contended.
      Label& cold_clock = NewColdLabel();
      Label& join_commit = NewColdLabel();
      base::GuestClock& clk = base::GuestClock::Global();
      const auto fast_ptr = reinterpret_cast<std::uintptr_t>(clk.fast_inline_state());
      const auto last_ptr = reinterpret_cast<std::uintptr_t>(clk.last_guest_ticks_atomic());

      std::uint32_t temp_mask = 0U;
      {
        ScopedTempGpr t0(*this, 0U, 0U);
        ScopedTempGpr t1(*this, RegBit(t0.X()), 1U);
        ScopedTempGpr t2(*this, RegBit(t0.X()) | RegBit(t1.X()), 2U);
        temp_mask = RegBit(t0.X()) | RegBit(t1.X()) | RegBit(t2.X());

        EmitLoadImm64(t0.X(), fast_ptr);
        cg.ldar(t1.X(), ptr(t0.X()));  // seq1 (even == uncontended)
        cg.tst(t1.X(), 1U);
        EmitCondBranch(NE, cold_clock);

        cg.ldr(cg.w16, ptr(t0.X(), 8U));  // fast_inline_ok
        cg.cmp(cg.w16, 0U);
        EmitCondBranch(EQ, cold_clock);

        cg.isb(SY);
        EmitMrsCntvct(cg.x17);             // host_now
        cg.ldr(cg.x16, ptr(t0.X(), 16U));  // base_host_counter
        cg.subs(cg.x17, cg.x17, cg.x16);
        cg.csel(cg.x17, cg.x17, cg.xzr, HI);      // delta = max(host_now - base, 0)
        cg.ldp(cg.x16, t2.X(), ptr(t0.X(), 24));  // x16 = acc_133_lo, t2 = acc_133_hi

        cg.dmb(ISHLD);
        cg.ldr(t0.X(), ptr(t0.X()));  // seq2
        cg.cmp(t1.X(), t0.X());
        EmitCondBranch(NE, cold_clock);

        // 128-bit overflow-free (acc_133 + delta * 133) >> 6:
        EmitLoadImm64(t0.X(), base::guest_tick_ratio_num);  // 133
        cg.mul(t1.X(), cg.x17, t0.X());
        cg.umulh(t0.X(), cg.x17, t0.X());
        cg.adds(t1.X(), t1.X(), cg.x16);
        cg.adc(t0.X(), t0.X(), t2.X());
        cg.extr(cg.x16, t0.X(), t1.X(), base::guest_tick_ratio_shift);  // >> 6

        // Monotonic floor against GuestClock::last_guest_ticks_ via FEAT_LSE LDUMAXAL:
        EmitLoadImm64(t0.X(), last_ptr);
        cg.ldumaxal(cg.x16, t1.X(), ptr(t0.X()));
        cg.cmp(cg.x16, t1.X());
        cg.csel(cg.x16, cg.x16, t1.X(), HI);

        cg.L(join_commit);
      }

      LiveSaveState live = ComputeLiveAcross(instr);
      live.gpr_mask &= ~temp_mask;
      DeferColdStub([this, &cold_clock, &join_commit, live]() {
        CodeGenerator& cold_cg = Asm();
        cold_cg.L(cold_clock);
        // XelloA64LoadClockHelper is 100% integer (__uint128_t), so guest FPCR stays untouched.
        EmitPushLiveRegs(live);
        EmitLoadImm64(cold_cg.x16, reinterpret_cast<std::uintptr_t>(&XelloA64LoadClockHelper));
        cold_cg.blr(cold_cg.x16);
        cold_cg.mov(cold_cg.x16, cold_cg.x0);
        EmitPopLiveRegs(live);
        cold_cg.b(join_commit);
      });

      CommitGpr(instr->dest, cg.x16);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
