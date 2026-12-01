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

void A64Emitter::EmitBumpReservationEpochAfterLse(const XReg& scratch_ptr) {
  if (env_.reservation_table == nullptr) {
    return;
  }
  CodeGenerator& cg = Asm();
  // StripeIndex(guest_addr) == (translated_offset >> 7) & 0xFFF across ALL VA/physical mirrors
  // (<0xA, 0xA, 0xC, and +0x1000-shifted 0xE). Bump ReservationGranule::epoch (+8) atomically
  // via FEAT_LSE LDADDL X16, XZR, [scratch_ptr] (STADDL) so racing lwarx/stwcx. never misses an
  // LSE update (C-12). Preserves x17 for EmitDirtyMarkAfterStore.
  cg.ubfx(cg.x16, cg.x17, 7U, 12U);
  EmitLoadImm64(scratch_ptr,
                reinterpret_cast<std::uintptr_t>(env_.reservation_table->granules_raw()));
  cg.add(scratch_ptr, scratch_ptr, cg.x16, LSL, 7U);
  cg.add(scratch_ptr, scratch_ptr, 8U);
  cg.movz(cg.x16, 1U);
  cg.ldaddl(cg.x16, cg.xzr, ptr(scratch_ptr));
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
      const bool check_mmio =
          (env_.mmio_read32_fn != nullptr) &&
          (dst->type == hir::TypeName::kInt32 || dst->type == hir::TypeName::kFloat32) &&
          !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      Label mmio_slow;
      Label done_label;

      if (check_mmio) {
        // Fast range check for Xbox 360 MMIO region [0x7F000000, 0x7FFFFFFF].
        cg.lsr(cg.w16, ea_w, 24U);
        cg.cmp(cg.w16, 0x7FU);
        cg.b(EQ, mmio_slow);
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
        cg.b(done_label);
        cg.L(mmio_slow);
        const LiveSaveState live = ComputeLiveAcross(instr);
        const bool restore_fpcr_on_mmio =
            ModuleHasVmxFp() && CurrentFpcrMode() != FpcrMode::kScalar;
        // Save guest_addr into w17 before EmitSaveLiveRegs in case ea_w was caller-saved.
        if (ea_w.getIdx() != reg_idx_scratch1) {
          cg.mov(cg.w17, ea_w);
        }
        EmitSaveLiveRegs(live);
        cg.mov(cg.w1, cg.w17);
        if (restore_fpcr_on_mmio) {
          EmitSyncScalarFpcr();
        }
        EmitLoadImm64(cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
        EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(env_.mmio_read32_fn));
        cg.blr(cg.x16);
        // Return value is host-endian 32-bit in w0. Move to w16 before restoring live regs!
        cg.mov(cg.w16, cg.w0);
        if (!be) {
          // MmioRead32 returns host-endian (big-endian decoded); if caller requested raw LE, swap.
          cg.rev(cg.w16, cg.w16);
        }
        EmitRestoreLiveRegs(live);
        if (dst->type == hir::TypeName::kFloat32) {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg d = DestVec(dst, tv.V());
          cg.fmov(SRegFor(d.getIdx()), cg.w16);
          CommitVec(dst, d);
        } else {
          CommitGpr32(dst, cg.w16);
        }
        if (restore_fpcr_on_mmio && CurrentFpcrMode() == FpcrMode::kVmx) {
          EmitSyncVmxFpcr();
        }
        cg.L(done_label);
      }
      return true;
    }

    case hir::Opcode::kStore: {
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* val = instr->src2.value;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool check_mmio =
          (env_.mmio_write32_fn != nullptr) &&
          (val->type == hir::TypeName::kInt32 || val->type == hir::TypeName::kFloat32) &&
          !hir::HasMemFlag(flags, hir::MemFlags::kKnownPhysicalDirect);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      Label mmio_slow;
      Label done_label;

      if (check_mmio) {
        cg.lsr(cg.w16, ea_w, 24U);
        cg.cmp(cg.w16, 0x7FU);
        cg.b(EQ, mmio_slow);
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
        cg.b(done_label);
        cg.L(mmio_slow);
        const LiveSaveState live = ComputeLiveAcross(instr);
        if (ea_w.getIdx() != reg_idx_scratch1) {
          cg.mov(cg.w17, ea_w);
        }
        if (val->type == hir::TypeName::kFloat32) {
          ScopedTempVec tv(*this, 0U, 0U);
          const VReg s = LoadVec(val, tv.V());
          cg.fmov(cg.w16, SRegFor(s.getIdx()));
        } else {
          const WReg s = LoadGpr32(val, cg.w16);
          if (s.getIdx() != reg_idx_scratch0) {
            cg.mov(cg.w16, s);
          }
        }
        if (!be) {
          cg.rev(cg.w16, cg.w16);
        }
        EmitSaveLiveRegs(live);
        const bool restore_fpcr_on_mmio =
            ModuleHasVmxFp() && CurrentFpcrMode() != FpcrMode::kScalar;
        cg.mov(cg.w1, cg.w17);
        cg.mov(cg.w2, cg.w16);
        if (restore_fpcr_on_mmio) {
          EmitSyncScalarFpcr();
        }
        EmitLoadImm64(cg.x0, reinterpret_cast<std::uintptr_t>(env_.backend_ptr));
        EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(env_.mmio_write32_fn));
        cg.blr(cg.x16);
        EmitRestoreLiveRegs(live);
        if (restore_fpcr_on_mmio && CurrentFpcrMode() == FpcrMode::kVmx) {
          EmitSyncVmxFpcr();
        }
        cg.L(done_label);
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
      const hir::HIRValue* ea_val = instr->src1.value;
      const hir::HIRValue* exp_val = instr->src2.value;
      const hir::HIRValue* des_val = instr->src3.value;
      const hir::HIRValue* dst = instr->dest;
      const auto flags = static_cast<hir::MemFlags>(instr->flags);
      const bool be = hir::HasMemFlag(flags, hir::MemFlags::kBigEndian);
      const bool is_64 = (dst->type == hir::TypeName::kInt64);

      const WReg ea_w = LoadGpr32(ea_val, cg.w17);
      EmitTranslateEaToX17(ea_w, flags);

      // Compute host pointer in a safe temp GPR so x17 stays preserved for EmitDirtyMarkAfterStore.
      ScopedTempGpr t_ptr(*this, 0U, 0U);
      ScopedTempGpr t_exp(*this, RegBit(t_ptr.X()), 1U);
      ScopedTempGpr t_des(*this, RegBit(t_ptr.X()) | RegBit(t_exp.X()), 2U);
      cg.add(t_ptr.X(), cg.x20, cg.x17);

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
        cg.casal(t_exp.X(), t_des.X(), ptr(t_ptr.X()));
        if (be) {
          cg.rev(t_exp.X(), t_exp.X());
        }
        EmitBumpReservationEpochAfterLse(t_ptr.X());
        EmitDirtyMarkAfterStore(ea_w, flags, 8U, IsGuaranteedSinglePageAccess(ea_val, 8U));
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
        cg.casal(t_exp.W(), t_des.W(), ptr(t_ptr.X()));
        if (be) {
          cg.rev(t_exp.W(), t_exp.W());
        }
        EmitBumpReservationEpochAfterLse(t_ptr.X());
        EmitDirtyMarkAfterStore(ea_w, flags, 4U, IsGuaranteedSinglePageAccess(ea_val, 4U));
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
      cg.add(t_ptr.X(), cg.x20, cg.x17);

      if (!be) {
        if (is_64) {
          const XReg delta = LoadGpr64(delta_val, t_delta.X());
          cg.ldaddal(delta, t_old.X(), ptr(t_ptr.X()));
          EmitBumpReservationEpochAfterLse(t_ptr.X());
          EmitDirtyMarkAfterStore(ea_w, flags, 8U, single_page);
          CommitGpr(dst, t_old.X());
        } else {
          const WReg delta = LoadGpr32(delta_val, t_delta.W());
          cg.ldaddal(delta, t_old.W(), ptr(t_ptr.X()));
          EmitBumpReservationEpochAfterLse(t_ptr.X());
          EmitDirtyMarkAfterStore(ea_w, flags, 4U, single_page);
          CommitGpr32(dst, t_old.W());
        }
      } else {
        // Big-endian atomic add via inline FEAT_LSE CASAL retry loop.
        ScopedTempGpr t_new(*this, RegBit(t_ptr.X()) | RegBit(t_old.X()) | RegBit(t_delta.X()), 3U);
        Label retry;
        if (is_64) {
          const XReg delta = LoadGpr64(delta_val, t_delta.X());
          cg.ldr(t_old.X(), ptr(t_ptr.X()));
          cg.L(retry);
          cg.rev(cg.x16, t_old.X());
          cg.add(t_new.X(), cg.x16, delta);
          cg.rev(t_new.X(), t_new.X());
          cg.mov(cg.x16, t_old.X());
          cg.casal(t_old.X(), t_new.X(), ptr(t_ptr.X()));
          cg.cmp(t_old.X(), cg.x16);
          cg.b(NE, retry);
          cg.rev(t_old.X(), t_old.X());
          EmitBumpReservationEpochAfterLse(t_ptr.X());
          EmitDirtyMarkAfterStore(ea_w, flags, 8U, single_page);
          CommitGpr(dst, t_old.X());
        } else {
          const WReg delta = LoadGpr32(delta_val, t_delta.W());
          cg.ldr(t_old.W(), ptr(t_ptr.X()));
          cg.L(retry);
          cg.rev(cg.w16, t_old.W());
          cg.add(t_new.W(), cg.w16, delta);
          cg.rev(t_new.W(), t_new.W());
          cg.mov(cg.w16, t_old.W());
          cg.casal(t_old.W(), t_new.W(), ptr(t_ptr.X()));
          cg.cmp(t_old.W(), cg.w16);
          cg.b(NE, retry);
          cg.rev(t_old.W(), t_old.W());
          EmitBumpReservationEpochAfterLse(t_ptr.X());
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
      cg.add(t_ptr.X(), cg.x20, cg.x17);

      if (is_64) {
        const XReg d_in = LoadGpr64(des_val, t_des.X());
        if (d_in.getIdx() != t_des.Idx()) {
          cg.mov(t_des.X(), d_in);
        }
        if (be) {
          cg.rev(t_des.X(), t_des.X());
        }
        cg.swpal(t_des.X(), t_old.X(), ptr(t_ptr.X()));
        if (be) {
          cg.rev(t_old.X(), t_old.X());
        }
        EmitBumpReservationEpochAfterLse(t_ptr.X());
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
        cg.swpal(t_des.W(), t_old.W(), ptr(t_ptr.X()));
        if (be) {
          cg.rev(t_old.W(), t_old.W());
        }
        EmitBumpReservationEpochAfterLse(t_ptr.X());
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
      cg.add(t_ptr.X(), cg.x20, cg.x17);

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
        EmitBumpReservationEpochAfterLse(t_ptr.X());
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
        EmitBumpReservationEpochAfterLse(t_ptr.X());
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
      if (ModuleHasVmxFp()) {
        EnsureFpcrMode(FpcrMode::kScalar);
      }
      const LiveSaveState live = ComputeLiveAcross(instr);
      EmitSaveLiveRegs(live);
      EmitLoadImm64(cg.x16, reinterpret_cast<std::uintptr_t>(&XelloA64LoadClockHelper));
      cg.blr(cg.x16);
      cg.mov(cg.x16, cg.x0);
      EmitRestoreLiveRegs(live);
      CommitGpr(instr->dest, cg.x16);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
