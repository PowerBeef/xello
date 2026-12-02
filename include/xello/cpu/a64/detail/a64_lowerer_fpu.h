// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_hir_lowerer.h"

#include <cstdint>

namespace xello::cpu::a64 {

namespace detail {

[[nodiscard]] constexpr Xbyak_aarch64::Cond FpCompareOpcodeToCond(hir::Opcode op) noexcept {
  // Exact ARM64 FCMP condition codes (NaN sets N=0, Z=0, C=1, V=1):
  //   Eq: EQ (Z==1) -> false on NaN
  //   Lt: MI (N==1) -> false on NaN (NOTE: LT would be true on NaN!)
  //   Le: LS (C==0 || Z==1) -> false on NaN
  //   Gt: GT (Z==0 && N==V) -> false on NaN
  //   Ge: GE (N==V) -> false on NaN
  //   Unordered: VS (V==1) -> true iff NaN
  switch (op) {
    case hir::Opcode::kFpCompareEq:
      return Xbyak_aarch64::EQ;
    case hir::Opcode::kFpCompareLt:
      return Xbyak_aarch64::MI;
    case hir::Opcode::kFpCompareLe:
      return Xbyak_aarch64::LS;
    case hir::Opcode::kFpCompareGt:
      return Xbyak_aarch64::GT;
    case hir::Opcode::kFpCompareGe:
      return Xbyak_aarch64::GE;
    case hir::Opcode::kFpCompareUnordered:
      return Xbyak_aarch64::VS;
    default:
      return Xbyak_aarch64::EQ;
  }
}

}  // namespace detail

template <typename RelocPolicy>
bool A64HirInstructionLowerer<RelocPolicy>::EmitFpuInstr(const hir::HIRInstr* instr) {
  using namespace Xbyak_aarch64;
  CodeGenerator& cg = Asm();
  const hir::Opcode op = instr->opcode;
  const hir::HIRValue* dst = instr->dest;

  switch (op) {
    case hir::Opcode::kFpAdd:
    case hir::Opcode::kFpSub:
    case hir::Opcode::kFpMul:
    case hir::Opcode::kFpDiv:
    case hir::Opcode::kFpMin:
    case hir::Opcode::kFpMax: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg d = DestVec(dst, tv2.V());

      if (dst->type == hir::TypeName::kFloat64) {
        const DReg dn = DRegFor(d.getIdx());
        const DReg a = DRegFor(s1.getIdx());
        const DReg b = DRegFor(s2.getIdx());
        switch (op) {
          case hir::Opcode::kFpAdd:
            cg.fadd(dn, a, b);
            break;
          case hir::Opcode::kFpSub:
            cg.fsub(dn, a, b);
            break;
          case hir::Opcode::kFpMul:
            cg.fmul(dn, a, b);
            break;
          case hir::Opcode::kFpDiv:
            cg.fdiv(dn, a, b);
            break;
          case hir::Opcode::kFpMin:
            cg.fminnm(dn, a, b);
            break;
          case hir::Opcode::kFpMax:
            cg.fmaxnm(dn, a, b);
            break;
          default:
            break;
        }
      } else {
        const SReg dn = SRegFor(d.getIdx());
        const SReg a = SRegFor(s1.getIdx());
        const SReg b = SRegFor(s2.getIdx());
        switch (op) {
          case hir::Opcode::kFpAdd:
            cg.fadd(dn, a, b);
            break;
          case hir::Opcode::kFpSub:
            cg.fsub(dn, a, b);
            break;
          case hir::Opcode::kFpMul:
            cg.fmul(dn, a, b);
            break;
          case hir::Opcode::kFpDiv:
            cg.fdiv(dn, a, b);
            break;
          case hir::Opcode::kFpMin:
            cg.fminnm(dn, a, b);
            break;
          case hir::Opcode::kFpMax:
            cg.fmaxnm(dn, a, b);
            break;
          default:
            break;
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpMulAdd:
    case hir::Opcode::kFpMulSub: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(s1) | RegBit(s2), 2U);
      const VReg s3 = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv3(*this, RegBit(s1) | RegBit(s2) | RegBit(s3), 3U);
      const VReg d = DestVec(dst, tv3.V());

      if (dst->type == hir::TypeName::kFloat64) {
        const DReg dn = DRegFor(d.getIdx());
        const DReg a = DRegFor(s1.getIdx());
        const DReg b = DRegFor(s2.getIdx());
        const DReg c = DRegFor(s3.getIdx());
        if (op == hir::Opcode::kFpMulAdd) {
          cg.fmadd(dn, a, b, c);
        } else {
          cg.fnmsub(dn, a, b, c);
        }
      } else {
        const SReg dn = SRegFor(d.getIdx());
        const SReg a = SRegFor(s1.getIdx());
        const SReg b = SRegFor(s2.getIdx());
        const SReg c = SRegFor(s3.getIdx());
        if (op == hir::Opcode::kFpMulAdd) {
          cg.fmadd(dn, a, b, c);
        } else {
          cg.fnmsub(dn, a, b, c);
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpNeg:
    case hir::Opcode::kFpAbs:
    case hir::Opcode::kFpSqrt:
    case hir::Opcode::kFpRecip:
    case hir::Opcode::kFpRsqrt: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s), 1U);
      const VReg d = DestVec(dst, tv1.V());
      const bool is_f64 = (dst->type == hir::TypeName::kFloat64);

      if (op == hir::Opcode::kFpNeg) {
        if (is_f64) {
          cg.fneg(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fneg(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        }
      } else if (op == hir::Opcode::kFpAbs) {
        if (is_f64) {
          cg.fabs(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fabs(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        }
      } else if (op == hir::Opcode::kFpSqrt) {
        if (is_f64) {
          cg.fsqrt(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
        } else {
          cg.fsqrt(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
        }
      } else if (op == hir::Opcode::kFpRecip) {
        ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
        if (is_f64) {
          cg.fmov(tv_one.D(), 1.0);
          cg.fdiv(DRegFor(d.getIdx()), tv_one.D(), DRegFor(s.getIdx()));
        } else {
          cg.fmov(tv_one.S(), 1.0);
          cg.fdiv(SRegFor(d.getIdx()), tv_one.S(), SRegFor(s.getIdx()));
        }
      } else {  // kFpRsqrt
        ScopedTempVec tv_one(*this, RegBit(s) | RegBit(d), 2U);
        if (is_f64) {
          cg.fsqrt(DRegFor(d.getIdx()), DRegFor(s.getIdx()));
          cg.fmov(tv_one.D(), 1.0);
          cg.fdiv(DRegFor(d.getIdx()), tv_one.D(), DRegFor(d.getIdx()));
        } else {
          cg.fsqrt(SRegFor(d.getIdx()), SRegFor(s.getIdx()));
          cg.fmov(tv_one.S(), 1.0);
          cg.fdiv(SRegFor(d.getIdx()), tv_one.S(), SRegFor(d.getIdx()));
        }
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpCompareEq:
    case hir::Opcode::kFpCompareLt:
    case hir::Opcode::kFpCompareLe:
    case hir::Opcode::kFpCompareGt:
    case hir::Opcode::kFpCompareGe:
    case hir::Opcode::kFpCompareUnordered: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s1 = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(s1), 1U);
      const VReg s2 = LoadVec(instr->src2.value, tv1.V());
      const WReg d = DestGpr32(dst, cg.w16);

      if (instr->src1.value->type == hir::TypeName::kFloat64) {
        cg.fcmp(DRegFor(s1.getIdx()), DRegFor(s2.getIdx()));
      } else {
        cg.fcmp(SRegFor(s1.getIdx()), SRegFor(s2.getIdx()));
      }
      cg.cset(d, detail::FpCompareOpcodeToCond(op));
      CommitGpr32(dst, d);
      return true;
    }

    case hir::Opcode::kFpSelect: {
      // Exact PowerPC fsel semantics: (!isnan(cond) && cond >= 0.0) ? true_val : false_val.
      // [S7-CPU-05.3]: Use pure integer bitwise IEEE-754 classification instead of `fcmp ..., #0.0`
      // so FPCR.FZ=1 (FPSCR.NI=1) NEVER flushes negative subnormals to -0.0 or raises sNaN flags:
      //   cond >= 0.0 (not NaN)  <=>  (bits <= +Inf) || ((bits << 1) == 0).
      // Condition LS (`C==0 || Z==1`) after `cmp bits, +Inf` + `ccmp (bits<<1), #0, #4, hi` is
      // TRUE iff `(bits <= +Inf)` (else sets NZCV=0b0100: Z=1 -> LS=true) OR `(bits == -0.0)`
      // (HI runs `cmp 0, #0` -> Z=1 -> LS=true), and FALSE for negative non-zero / any NaN!
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg vc = LoadVec(instr->src1.value, tv0.V());
      ScopedTempVec tv1(*this, RegBit(vc), 1U);
      const VReg vt = LoadVec(instr->src2.value, tv1.V());
      ScopedTempVec tv2(*this, RegBit(vc) | RegBit(vt), 2U);
      const VReg vf = LoadVec(instr->src3.value, tv2.V());
      ScopedTempVec tv3(*this, RegBit(vc) | RegBit(vt) | RegBit(vf), 3U);
      const VReg d = DestVec(dst, tv3.V());

      if (instr->src1.value->type == hir::TypeName::kFloat64) {
        cg.fmov(cg.x16, DRegFor(vc.getIdx()));
        cg.movz(cg.x17, 0x7FF0U, 48U);
        cg.cmp(cg.x16, cg.x17);
        cg.lsl(cg.x16, cg.x16, 1U);
        cg.ccmp(cg.x16, 0U, 4U, HI);
      } else {
        cg.fmov(cg.w16, SRegFor(vc.getIdx()));
        cg.movz(cg.w17, 0x7F80U, 16U);
        cg.cmp(cg.w16, cg.w17);
        cg.lsl(cg.w16, cg.w16, 1U);
        cg.ccmp(cg.w16, 0U, 4U, HI);
      }
      if (dst->type == hir::TypeName::kFloat64) {
        cg.fcsel(DRegFor(d.getIdx()), DRegFor(vt.getIdx()), DRegFor(vf.getIdx()), LS);
      } else {
        cg.fcsel(SRegFor(d.getIdx()), SRegFor(vt.getIdx()), SRegFor(vf.getIdx()), LS);
      }
      CommitVec(dst, d);
      return true;
    }

    case hir::Opcode::kFpIsNan: {
      ScopedTempVec tv0(*this, 0U, 0U);
      const VReg s = LoadVec(instr->src1.value, tv0.V());
      const WReg d = DestGpr32(dst, cg.w16);
      if (instr->src1.value->type == hir::TypeName::kFloat64) {
        cg.fcmp(DRegFor(s.getIdx()), DRegFor(s.getIdx()));
      } else {
        cg.fcmp(SRegFor(s.getIdx()), SRegFor(s.getIdx()));
      }
      cg.cset(d, VS);
      CommitGpr32(dst, d);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace xello::cpu::a64
